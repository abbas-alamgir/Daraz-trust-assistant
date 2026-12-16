"""Ready-made request payloads for POST /api/v1/analyze: tests, the engine evaluation and the live demo use the same cases.

The reviews are written by hand (clean = varied, specific; suspicious = copy-pasted praise). Reviewer ids "ring0".."ring7"
match the accounts that `python ml/seed_graph_store.py --demo-ring` adds to the graph store (clearly synthetic demo data).
"""
GENUINE = [
    (5, "Delivery took four days, the zip works fine and the stitching is solid. Colour matches the photos."),
    (4, "Size is slightly bigger than I expected but the fabric is nice. Packaging was good."),
    (3, "Average quality for the price, the strap feels thin. Arrived a day late."),
    (5, "Bought for my sister, she liked it. Seller answered my questions quickly before I ordered."),
    (2, "Colour faded after two washes, disappointed. Support offered a partial refund."),
    (4, "Good for daily office use, fits a 14 inch laptop with a little room to spare."),
    (5, "The handle is comfortable and the lining is neat. I use it every day on the bus."),
    (3, "Looks nicer in the pictures; the leather smells a bit strong at first but that fades."),
    (4, "Ordered on Monday, it arrived Thursday in a sturdy box. Two inside pockets, one is small."),
    (1, "Strap tore at the stitching after three weeks. Returned it and got my money back."),
    (5, "Exactly what I wanted for travel, light and roomy. Zipper glides well."),
    (4, "Decent value. The colour is a deeper brown than the photo but I like it."),
    (2, "Smaller than I thought from the description. Laptop does not fit, only a tablet."),
    (5, "Gift for my father, he carries his papers in it. Looks smart and holds its shape."),
]
SPAM = [(5, "Best product best seller highly recommended buy now!!!")] * 8 + [(5, "good")] * 3 + GENUINE[:4]
COMPS = [3800, 4100, 3950, 4300, 4000, 4200, 3900, 4050]
VARIED = " ".join(f"feature{i} detail{i % 9} spec{i} material{i * 3} size{i % 5}" for i in range(80))

GOOD_SELLER = {"name": "Good Shop", "rating": 4.5, "positive_rating_pct": 93, "product_count": 140, "review_count": 4200,
               "rating_distribution": {"1": 150, "2": 120, "3": 300, "4": 1100, "5": 2530}, "account_age_days": 1800}
BAD_SELLER = {"name": "New Shop", "rating": 5.0, "positive_rating_pct": 99, "product_count": 6, "review_count": 60,
              "rating_distribution": {"1": 0, "2": 0, "3": 1, "4": 2, "5": 57}, "account_age_days": 25}


def product(url="https://demo.test/p/clean", **kw):
    base = {"name": "Leather bag", "url": url, "price": 4000, "original_price": 4900, "spec_count": 9, "description": VARIED,
            "image_urls": [f"i{i}" for i in range(5)], "comparable_prices": COMPS}
    base.update(kw)
    return base


def reviews(pairs, ids=True, day=None, id_fn=None):
    return [{"rating": r, "text": t,
             **({"reviewer_id": (id_fn(i) if id_fn else f"user{i}")} if ids else {}),
             **({"timestamp": f"2026-11-{day:02d}T10:00:00"} if day else {})} for i, (r, t) in enumerate(pairs)]


def suspicious_product():
    return product("https://demo.test/p/suspicious", price=1100, original_price=6500, spec_count=2,
                   description="best product buy now " * 40, image_urls=["i0"])


CASES = {
    "clean": lambda: {"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)},
    "suspicious_everything": lambda: {"product": suspicious_product(), "seller": BAD_SELLER,
                                      "reviews": reviews(SPAM, day=5, id_fn=lambda i: f"ring{i % 8}")},
    "bad_seller_only": lambda: {"product": product(), "seller": BAD_SELLER, "reviews": reviews(GENUINE)},
    "manipulated_reviews_only": lambda: {"product": product(), "seller": GOOD_SELLER, "reviews": reviews(SPAM, day=5)},
    "odd_listing_only": lambda: {"product": suspicious_product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)},
    "product_page_only": lambda: {"product": product()},
}
