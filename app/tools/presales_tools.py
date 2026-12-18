"""售前 4 个工具：search_products / get_product_detail / search_buying_guide / add_to_cart。"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.infra.store import Store
from app.rag.retriever import retrieve
from app.tools.registry import ToolBusinessError, ToolContext, ToolSpec, register


class SearchProductsArgs(BaseModel):
    query: str = Field(default="", max_length=60, description="商品关键词，如 耳机/手环/充电器")
    max_price: float | None = Field(default=None, ge=0, le=100000, description="预算上限（元）")
    use_case: str = Field(default="", max_length=20, description="使用场景：跑步/通勤/降噪/音乐/睡眠等")
    category: str = Field(default="", max_length=20, description="商品类目")
    limit: int = Field(default=5, ge=1, le=12)


def _score_product(product: dict, query: str, use_case: str, category: str) -> int:
    text = f"{product['name']} {product.get('category','')} {product.get('description','')} " \
           f"{' '.join(product.get('tags', []))}"
    score = 0
    terms = [t for t in (query or "").split() if t] + [use_case, category]
    for term in terms:
        term = (term or "").strip()
        if term and term in text:
            score += 3
    combined = f"{query} {use_case}"
    for kw in ["耳机", "手环", "手表", "充电", "配件", "耳塞", "跑步", "运动", "通勤", "降噪", "便宜", "防水"]:
        if kw in combined and kw in text:
            score += 2
    return score


def _catalog_cached(key: str, producer):
    """只读商品目录缓存（Redis，写失效靠 catalog 命名空间版本号）。"""
    from app.infra.cache import get_cache

    cache = get_cache()
    full_key = f"catalog:{cache.namespace_version('catalog')}:{key}"
    hit = cache.get_json(full_key)
    if hit is not None:
        return hit
    data = producer()
    cache.set_json(full_key, data, ttl=180)
    return data


def search_products(args: SearchProductsArgs, ctx: ToolContext, store: Store) -> dict:
    def _build() -> dict:
        products = store.list_products()
        matched = []
        for p in products:
            if args.max_price is not None and p["price"] > args.max_price:
                continue
            if args.category and args.category not in f"{p['category']} {' '.join(p['tags'])}":
                continue
            score = _score_product(p, args.query, args.use_case, args.category)
            if args.query or args.use_case or args.category:
                if score <= 0:
                    continue
            if args.category and not args.query and not args.use_case:
                score = 1
            matched.append((score, p))
        matched.sort(key=lambda x: (-x[0], x[1]["price"]))
        results = []
        for score, p in matched[: args.limit]:
            total_stock = sum(int(v) for v in p["stock_by_size"].values())
            results.append({
                "sku": p["sku"], "name": p["name"], "category": p["category"], "price": p["price"],
                "promo": p["promo"], "total_stock": total_stock, "tags": p["tags"],
                "description": p["description"], "match_score": score,
            })
        return {"items": results, "count": len(results)}

    key = f"search_products:{args.query}:{args.max_price}:{args.use_case}:{args.category}:{args.limit}"
    return _catalog_cached(key, _build)


class ProductDetailArgs(BaseModel):
    sku: str = Field(min_length=3, max_length=32, description="商品 SKU，如 SKU-EB-101")


def get_product_detail(args: ProductDetailArgs, ctx: ToolContext, store: Store) -> dict:
    p = store.get_product(args.sku)
    if not p:
        raise ToolBusinessError("NOT_FOUND", f"没有找到 SKU 为 {args.sku} 的商品")

    def _build() -> dict:
        total_stock = sum(int(v) for v in p["stock_by_size"].values())
        return {"product": p, "total_stock": total_stock, "in_stock": total_stock > 0}

    return _catalog_cached(f"product_detail:{args.sku.upper()}", _build)


class BuyingGuideArgs(BaseModel):
    query: str = Field(min_length=1, max_length=80, description="选购问题")
    top_k: int = Field(default=3, ge=1, le=5)


def search_buying_guide(args: BuyingGuideArgs, ctx: ToolContext, store: Store) -> dict:
    result = retrieve(store, args.query, "buying_guide", top_k=args.top_k)
    chunks = [
        {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "heading": c["heading"],
         "content": c["content"], "score": round(c["rrf"], 4)}
        for c in result["chunks"]
    ]
    return {"chunks": chunks, "no_answer": result["no_answer"], "doc_type": "buying_guide"}


class AddToCartArgs(BaseModel):
    sku: str = Field(min_length=3, max_length=32)
    quantity: int = Field(default=1, ge=1, le=5, description="数量 1-5，超过 5 件需要分多次或联系人工")


def add_to_cart(args: AddToCartArgs, ctx: ToolContext, store: Store) -> dict:
    p = store.get_product(args.sku)
    if not p:
        raise ToolBusinessError("NOT_FOUND", f"没有找到 SKU 为 {args.sku} 的商品")
    total_stock = sum(int(v) for v in p["stock_by_size"].values())
    if total_stock < args.quantity:
        raise ToolBusinessError("OUT_OF_STOCK", f"{p['name']} 库存不足，当前可售 {total_stock} 件")
    item = store.add_cart_item(ctx.thread_id, p["sku"], args.quantity)
    item.update({"name": p["name"], "price": p["price"], "note": "已加入购物车，尚未下单付款，可随时撤销"})
    return item


def register_presales_tools() -> None:
    register(ToolSpec(
        name="search_products", group="presales", level="L0",
        description="按关键词、预算上限、使用场景筛选商品，返回最多 12 个候选（含价格、促销、库存、描述与标签）。query 为空时返回目录（可按预算/场景过滤）。",
        params_model=SearchProductsArgs, fn=search_products,
    ))
    register(ToolSpec(
        name="get_product_detail", group="presales", level="L0",
        description="查询单个商品的详情：规格参数、各颜色/尺码库存、促销活动。",
        params_model=ProductDetailArgs, fn=get_product_detail,
    ))
    register(ToolSpec(
        name="search_buying_guide", group="presales", level="L0",
        description="检索售前选购指南知识库（跑步/通勤/降噪/预算/尺码/保养），返回带 chunk_id 的片段。",
        params_model=BuyingGuideArgs, fn=search_buying_guide,
    ))
    register(ToolSpec(
        name="add_to_cart", group="presales", level="L1",
        description="把指定 SKU 以指定数量（1-5）加入当前会话购物车；可撤销，不涉及付款。",
        params_model=AddToCartArgs, fn=add_to_cart,
    ))
