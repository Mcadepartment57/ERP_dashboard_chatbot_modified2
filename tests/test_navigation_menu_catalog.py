from pipeline.navigation_menu_catalog import (
    load_navigation_menu_catalog,
    menu_name_for_document_module,
)


EXPECTED_MENU_NAMES = {
    "CUSTOMER MASTER": "Customer",
    "PRODUCT MASTER": "Product Master",
    "RECEIPT": "Receipts",
    "WAREHOUSE LOCATION": "Warehouse/Location Master",
    "PRODUCT CATEGORY": "Product Category",
    "PRODUCT STOCK TYPE": "Product Stock Types",
    "UNIT OF MEASURE": "Units Of Measure",
    "PRODUCT TYPE": "Product Types",
    "PROFORMA INVOICE": "Proforma Invoice",
    "RECEIVABLE INVOICE": "Receivable Invoice",
    "CUSTOMER ACCOUNTING INVOICE": "Customer Accounting Invoice",
    "CUSTOMER LEDGER": "Customer Ledger",
    "QUOTATION STATUS SUMMARY": "Quotation-Summary",
    "HSN/SAC REPORT": "HSN Report",
    "CUSTOMER ACCOUNTING INVOICE SUMMARY": "Customer Account Invoice Summary",
    "CUSTOMER SALES REPORT": "Customer Sales Report",
    "CUSTOMER TRANSACTION REPORT": "Customer Transaction Report",
    "CUSTOMER ORDER SUMMARY": "Sales / Rental Order-Inquiry",
    "DELIVERY NOTE SUMMARY": "Delivery Note-Inquiry",
    "INVOICE TRADING SUMMARY": "Invoice(Sales)-Inquiry",
    "RECEIVABLE INVOICE SUMMARY": "Receivable Invoice - Inquiry",
    "INVOICE SUMMARY - ALL": "Invoice Summary-All",
    "QUOTATION REVISION SUMMARY": "Quotation Revision",
    "AGING A/R REPORT": "Aging AR Report",
    "SALES RETURN SUMMARY": "Sales Return-Inquiry",
    "MANUAL SALES INVOICE SUMMARY": "Manual Invoice-Inquiry",
    "PROFORMA INVOICE SUMMARY": "Proforma Invoice-Inquiry",
    "AGED A/R": "AgedAR",
    "SALES TYPE": "Sales Type",
    "CUSTOMER TYPE": "Customer Type",
    "PRODUCT SET": "Product Set",
    "PRODUCT OFFER": "Product Offer",
    "LEDGER ENQUIRY": "Ledger Entry-Inquiry",
    "MANUAL INVOICE": "Manual Invoice",
    "MANUAL CREDIT NOTE": "Manual Credit Note",
    "DEFAULT TERMS AND CONDITION": "Default Terms and Conditions",
    "SALES COMMISSION": "Sales Commision",
}


def test_navigation_menu_catalog_matches_reviewed_erp_menu_names():
    assert len(load_navigation_menu_catalog()) == len(EXPECTED_MENU_NAMES)
    assert {
        module: menu_name_for_document_module(module)
        for module in EXPECTED_MENU_NAMES
    } == EXPECTED_MENU_NAMES


def test_navigation_menu_catalog_normalizes_index_formatting_only():
    assert menu_name_for_document_module(
        "** **CUSTOMER** **MASTER** **"
    ) == "Customer"
    assert menu_name_for_document_module("unknown module") is None
