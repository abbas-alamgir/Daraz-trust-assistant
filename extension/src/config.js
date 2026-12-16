/* Daraz Trust Assistant - extraction settings.
 *
 * !!! THE SELECTORS BELOW ARE UNVERIFIED DEFAULTS !!!
 * They are written from what Lazada-family product pages looked like; Daraz changes its pages, and this file was written
 * without access to daraz.pk. When a field shows a cross (x) in the panel's "What was read from this page" list, open
 * DevTools (F12) on the product page, inspect the element, and add its CSS selector to the FRONT of the matching list.
 * Each list is tried in order; the first selector that finds something wins. Nothing else needs editing.
 * See extension/README.md, section "Fixing selectors".
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function () {
  const CONFIG = {
    marketplace: "daraz",
    // product pages look like  https://www.daraz.pk/products/some-name-i123456789-s987654321.html
    productUrlPattern: /\/products\/[^?#]*-i(\d+)(?:-s\d+)?\.html/i,

    // hard limits that mirror the API (backend/app/schemas.py); the request builder enforces them
    limits: { reviews: 100, reviewText: 3000, description: 10000, name: 500, url: 1000, sellerName: 200, category: 200, images: 20, imageUrl: 500, comparables: 100 },

    product: {
      title: ["h1.pdp-mod-product-badge-title", ".pdp-mod-product-badge-title", "[data-spm='product_title'] h1", "h1"],
      price: [".pdp-price_type_normal", ".pdp-product-price .pdp-price", "[class*='pdp-price_type_normal']"],
      originalPrice: [".pdp-price_type_deleted", ".pdp-product-price del", "[class*='pdp-price_type_deleted']"],
      specItems: [".pdp-mod-specification li", ".specification-keys li", ".pdp-product-detail li.key-li", ".key-li"],
      description: [".pdp-product-desc", "#module_product_detail", ".html-content", "[class*='product-detail']"],
      gallery: [".item-gallery__thumbnail-image", ".gallery-preview-panel img", ".item-gallery img"],
      breadcrumb: [".breadcrumb_item_anchor", ".breadcrumb li a", "[class*='breadcrumb'] a"],
      // other items shown on the page; ONLY used when the user turns "use related prices" on (may be different products!)
      relatedCards: ["[class*='recommend'] [class*='card']", ".card-item"],
      relatedPrice: ["[class*='price']"],
    },

    seller: {
      container: [".seller-container", ".pdp-block__seller", "[class*='seller-info']", "[class*='seller']"],
      name: [".seller-name__detail-name", ".seller-name__detail a", "a[href*='/shop/']", "[class*='seller-name']"],
      // the label that precedes the percentage, e.g. "Positive Seller Ratings 88%"
      positiveLabel: /positive\s+seller\s+ratings?/i,
    },

    reviews: {
      item: [".mod-reviews .item", ".review-item", ".mod-reviews li", "[class*='review'] .item"],
      text: [".item-content .content", ".content", "[class*='review-content']"],
      name: [".middle .title", ".reviewer-name", "[class*='reviewer']"],
      date: [".top .title.right", ".review-date", "[class*='date']"],
      // star images: filled stars come first, so the count of images that look like the FIRST one is the rating
      starImages: [".container-star img.star", "img.star", "[class*='star'] img"],
      ratingAttrs: ["data-rating", "aria-label", "title"],
    },
  };
  return { CONFIG };
});
