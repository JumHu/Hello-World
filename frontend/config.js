/* 前端配置：前端与后端分离部署，这里指定后端地址。
   本地开发默认 http://127.0.0.1:8000；生产可改成同域 /api 网关地址。 */
window.SHOP_CONFIG = {
  API_BASE: "http://127.0.0.1:8000",
  REQUEST_TIMEOUT_MS: 120000
};
