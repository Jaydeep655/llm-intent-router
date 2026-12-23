"""Which team handles each intent. The first rule that matches wins."""
TEAMS = [("Fraud and security", ["compromised", "stolen", "lost_or_stolen", "unrecognised", "not_recognised", "disposable", "passcode",
                                 "pin", "verify", "identity", "why_verify"]),
         ("Cards", ["card"]), ("Transfers", ["transfer", "beneficiary", "receiving_money"]),
         ("Top-ups", ["top_up", "topping_up"]), ("Cash and ATM", ["cash", "atm"]),
         ("Payments and FX", ["exchange", "currenc", "fiat", "payment", "direct_debit", "refund", "extra_charge",
                              "pending", "declined", "reverted", "balance"]),
         ("Account", ["account", "age_limit", "country_support", "edit_personal", "terminate", "apple_pay",
                      "virtual", "get_physical"])]


def team(intent):
    return next((t for t, keys in TEAMS if any(k in intent for k in keys)), "General support")


def pretty(intent):
    return intent.replace("_", " ").capitalize()
