import re


# Common abbreviations in ERP context
ABBREVIATIONS = {
    "cust": "customer", "custmr": "customer", "custmer": "customer",
    "inv": "invoice", "invs": "invoices",
    "prod": "product", "prods": "products",
    "qty": "quantity", "qnty": "quantity",
    "amt": "amount", "amnt": "amount",
    "bal": "balance", "blnc": "balance",
    "addr": "address",
    "mob": "mobile", "phn": "phone",
    "tel": "telephone",
    "yr": "year", "yrs": "years",
    "mo": "month", "mos": "months",
    "wk": "week", "wks": "weeks",
    "num": "number",
    "rcpt": "receipt",
    "pymnt": "payment", "pymt": "payment",
    "dlvry": "delivery",
    "ordr": "order",
    "slsmn": "salesman",
    # Additional common abbreviations
    "rcv": "receivable", "recv": "receivable",
    "coll": "collection", "colln": "collection",
    "outst": "outstanding",
    "pndg": "pending",
    "dsc": "discount",
    "grp": "group",
    "rpt": "report",
    "smry": "summary",
    "dtl": "detail", "dtls": "details",
    "sup": "supplier", "supp": "supplier",
    "stk": "stock",
    "trn": "transaction", "txn": "transaction",
    "acc": "account", "acct": "account",
    "ldgr": "ledger",
}

# Common misspellings in ERP context
MISSPELLINGS = {
    "cusotmer": "customer", "custmor": "customer", "cusomer": "customer",
    "invioce": "invoice", "invocie": "invoice", "inovice": "invoice",
    "balence": "balance", "balanse": "balance", "balnce": "balance",
    "payemnt": "payment", "paymnet": "payment",
    "pendign": "pending", "panding": "pending",
    "recievable": "receivable", "recivable": "receivable",
    "oustanding": "outstanding", "outstandng": "outstanding",
    "quantiy": "quantity", "quantty": "quantity",
    "prodcut": "product", "proudct": "product",
    "produtcs": "products", "prducts": "products", "prodcuts": "products",
    "prodcuct": "product", "proudcts": "products", "produts": "products",
    "custmer": "customer",
    "purhcase": "purchase", "puchase": "purchase", "purcahse": "purchase",
    "saels": "sales", "slaes": "sales",
    "toatl": "total", "totla": "total",
    "adress": "address", "addrss": "address",
    "supplir": "supplier", "suplier": "supplier",
    "delivry": "delivery", "delivary": "delivery",
    # Additional misspellings
    "colection": "collection", "collecton": "collection",
    "colllection": "collection",
    "ledgar": "ledger", "legder": "ledger",
    "reciet": "receipt", "reciept": "receipt",
    "discont": "discount", "disount": "discount",
    "salsman": "salesman", "sailsman": "salesman",
    "trasaction": "transaction", "transacton": "transaction",
    "acount": "account", "acccount": "account",
    "summery": "summary", "sumary": "summary",
    "detials": "details", "detils": "details",
    "tody": "today", "toady": "today",
    "yesturday": "yesterday", "yestarday": "yesterday",
    "montly": "monthly", "monthley": "monthly",
    # Quotation variants
    "quottion": "quotation", "quotion": "quotation", "quoation": "quotation",
    "qutoation": "quotation", "qoutation": "quotation", "qutation": "quotation",
    "quatation": "quotation", "quotaion": "quotation",
    "qoute": "quote", "qute": "quote",
    # Enquiry / inquiry variants
    "enqury": "enquiry", "enquery": "enquiry", "enqiry": "enquiry", "enuiry": "enquiry",
    "inqury": "inquiry", "inqiry": "inquiry", "inuiry": "inquiry",
    # Proposal / approval / conversion variants
    "proposel": "proposal", "propsal": "proposal", "propasal": "proposal",
    "aprroved": "approved", "aproved": "approved", "approvd": "approved",
    "convertd": "converted", "converrted": "converted", "convereted": "converted",
}

# Month name normalization
MONTH_NAMES = {
    "jan": "January", "feb": "February", "mar": "March",
    "apr": "April", "may": "May", "jun": "June",
    "jul": "July", "aug": "August", "sep": "September",
    "sept": "September", "oct": "October", "nov": "November",
    "dec": "December",
}


class QueryPreprocessor:
    """Clean, normalize, and fix user queries before intent classification."""

    def preprocess(self, query: str) -> str:
        """Full preprocessing pipeline."""
        query = query.strip()
        if not query:
            return query
        query = self._correct_misspellings(query)
        query = self._expand_abbreviations(query)
        query = self._normalize_months(query)
        query = self._normalize_whitespace(query)
        return query

    def _expand_abbreviations(self, query: str) -> str:
        words = query.split()
        expanded = []
        for w in words:
            lower = w.lower().rstrip(".,?!")
            punct = w[len(lower):]  # trailing punctuation
            if lower in ABBREVIATIONS:
                expanded.append(ABBREVIATIONS[lower] + punct)
            else:
                expanded.append(w)
        return " ".join(expanded)

    def _correct_misspellings(self, query: str) -> str:
        for wrong, right in MISSPELLINGS.items():
            query = re.sub(rf"\b{wrong}\b", right, query, flags=re.IGNORECASE)
        return query

    def _normalize_months(self, query: str) -> str:
        """Convert 'jan' -> 'January', etc., only as standalone words."""
        words = query.split()
        normalized = []
        for w in words:
            lower = w.lower().rstrip(".,?!")
            punct = w[len(lower):]
            if lower in MONTH_NAMES:
                normalized.append(MONTH_NAMES[lower] + punct)
            else:
                normalized.append(w)
        return " ".join(normalized)

    def _normalize_whitespace(self, query: str) -> str:
        return " ".join(query.split())
