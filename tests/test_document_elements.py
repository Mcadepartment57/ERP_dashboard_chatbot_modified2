from pipeline.document_elements import (
    element_name_key,
    extract_documented_ui_elements,
    merge_requested_entities,
    normalize_requested_entities,
    requested_entities_from_catalog,
    ui_element_identity_compatible,
    ui_element_name_score,
    ui_element_type_affinity,
    ui_element_variant_specificity,
)


def test_extracts_independent_ui_element_facts_from_documented_bullets():
    facts = extract_documented_ui_elements(
        """
- **Job Type:** Classifies the type of work associated with the quotation.
- **Site Name:** Identifies the customer or project site.
- **Site Location:** Records the physical location of the selected site.
- **Save** : Stores the current record.
"""
    )

    assert [fact["canonical_name"] for fact in facts] == [
        "Job Type",
        "Site Name",
        "Site Location",
        "Save",
    ]
    assert facts[2]["description"] == (
        "Records the physical location of the selected site."
    )


def test_extracts_multiple_emphasized_definitions_from_one_bullet():
    facts = extract_documented_ui_elements(
        "- **Type**: Classifies the item. **Code**: Identifies the item."
    )

    assert facts == [
        {
            "canonical_name": "Type",
            "description": "Classifies the item.",
            "aliases": ["Type"],
            "entity_type": "ui_element",
        },
        {
            "canonical_name": "Code",
            "description": "Identifies the item.",
            "aliases": ["Code"],
            "entity_type": "ui_element",
        },
    ]


def test_typed_document_labels_expose_suffix_free_source_aliases():
    facts = extract_documented_ui_elements(
        """
- **Show Type toggle:** Shows or hides item type details.
- **Create Receipt toggle:** Enables receipt creation.
- **Round Off checkbox:** Applies the final rounding adjustment.
- **CESS Amount column:** Shows the calculated CESS value.
"""
    )

    assert facts[0]["aliases"] == ["Show Type toggle", "Show Type"]
    assert facts[1]["aliases"] == [
        "Create Receipt toggle",
        "Create Receipt",
    ]
    assert facts[2]["aliases"] == ["Round Off checkbox", "Round Off"]
    assert facts[3]["aliases"] == ["CESS Amount column", "CESS Amount"]


def test_requested_column_role_matches_documented_visible_label():
    assert ui_element_name_score("cess amount column", ["CESS Amount"]) == 1.0
    assert ui_element_identity_compatible(
        "cess amount column",
        ["CESS Amount"],
    )


def test_element_name_key_normalizes_enquiry_spelling_variant():
    assert element_name_key("Quotation Enquiry Button") == element_name_key(
        "Quotation Inquiry Button"
    )


def test_one_letter_abbreviation_matches_documented_ui_label():
    assert ui_element_name_score(
        "manual d.note no",
        ["Manual Delivery Note No"],
    ) >= 0.97
    assert ui_element_identity_compatible(
        "manual d.note no",
        ["Manual Delivery Note No"],
    )


def test_bare_column_qualifier_is_not_treated_as_requested_field():
    entities = normalize_requested_entities(
        [
            {
                "name": "template id",
                "entity_type": "field",
                "evidence": "template id",
            },
            {
                "name": "template name",
                "entity_type": "field",
                "evidence": "template name",
            },
            {
                "name": "document type",
                "entity_type": "field",
                "evidence": "document type",
            },
            {
                "name": "action",
                "entity_type": "column",
                "evidence": "action",
            },
            {
                "name": "duplicate template",
                "entity_type": "column",
                "evidence": "duplicate template",
            },
            {
                "name": "column",
                "entity_type": "column",
                "evidence": "column",
            },
        ],
        (
            "give me details about the template id template name document "
            "type action duplicate template column in that"
        ),
    )

    assert [entity["name"] for entity in entities] == [
        "template id",
        "template name",
        "document type",
        "action",
        "duplicate template",
    ]


def test_column_entity_type_is_preserved_from_planner():
    entities = normalize_requested_entities(
        [{
            "name": "CESS Amount",
            "entity_type": "column",
            "evidence": "cess amount column",
        }],
        "what is the use of cess amount column",
    )

    assert entities == [{
        "name": "CESS Amount",
        "entity_type": "column",
        "evidence": "cess amount column",
    }]


def test_qualified_document_labels_expose_visible_label_aliases():
    facts = extract_documented_ui_elements(
        """
- Sales Order (copy control): Opens saved Sales Orders.
- Sales Invoice (navigation control): Opens the Sales Invoice form.
"""
    )

    assert facts[0]["aliases"] == [
        "Sales Order (copy control)",
        "Sales Order",
    ]
    assert facts[1]["aliases"] == [
        "Sales Invoice (navigation control)",
        "Sales Invoice",
    ]


def test_extracts_plain_text_after_a_separate_bullet_marker():
    facts = extract_documented_ui_elements(
        "\u2022\nGST Enable: Enables GST calculations for the record.\n"
    )

    assert facts[0]["canonical_name"] == "GST Enable"


def test_extracts_pymupdf_markdown_emphasized_bullets():
    facts = extract_documented_ui_elements(
        """
_- Save button: Saves the sales commission record._
_- Save & Print button: Saves and prints the sales commission record._
_- Distribution button: Opens distribution details for the sales commission entry._
_- Commission No: Captures or displays the sales commission document number._
_- Received Amount: Displays the received payment amount against the invoice._
_- Commission (%): Captures or displays the commission percentage._
_- Commission: Displays the calculated commission amount for the line._
"""
    )

    assert [fact["canonical_name"] for fact in facts] == [
        "Save button",
        "Save & Print button",
        "Distribution button",
        "Commission No",
        "Received Amount",
        "Commission (%)",
        "Commission",
    ]


def test_sales_commission_no_comma_query_recovers_catalog_entities():
    facts = extract_documented_ui_elements(
        """
_- Save button: Saves the sales commission record._
_- Save & Print button: Saves and prints the sales commission record._
_- Distribution button: Opens distribution details for the sales commission entry._
_- Commission No: Captures or displays the sales commission document number._
_- Received Amount: Displays the received payment amount against the invoice._
"""
    )
    catalog = requested_entities_from_catalog(
        (
            "give me the details about these fields in the sales commission "
            "form save save and print distribution and commission no and in "
            "the table received amount column"
        ),
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == [
        "Save",
        "Save & Print",
        "Distribution",
        "Commission No",
        "Received Amount",
    ]


def test_sales_commission_commission_columns_tolerate_typo():
    facts = extract_documented_ui_elements(
        """
_- Commission (%): Captures or displays the commission percentage._
_- Commission: Displays the calculated commission amount for the line._
"""
    )
    catalog = requested_entities_from_catalog(
        "what about the commission % and commision columns in that",
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == [
        "Commission (%)",
        "Commission",
    ]
    assert ui_element_name_score("commision", ["Commission"]) >= 0.90
    assert ui_element_identity_compatible("commision", ["Commission"])


def test_redundant_layout_qualified_footer_fact_is_not_exposed():
    facts = extract_documented_ui_elements(
        """
- Total Commission: Displays the total commission amount.
- Total Commission footer: Displays the final payable commission total.
"""
    )

    assert [fact["canonical_name"] for fact in facts] == ["Total Commission"]


def test_layout_qualified_fact_is_kept_without_visible_base_label():
    facts = extract_documented_ui_elements(
        "- Aging bucket footer totals: Displays consolidated aging buckets."
    )

    assert [fact["canonical_name"] for fact in facts] == [
        "Aging bucket footer totals",
    ]


def test_requested_entity_plan_requires_exact_current_query_evidence():
    query = "what is the use of job type and site name fields"
    entities = normalize_requested_entities(
        [
            {
                "name": "Job Type",
                "entity_type": "field",
                "evidence": "job type",
            },
            {
                "name": "Site Location",
                "entity_type": "field",
                "evidence": "site location",
            },
        ],
        query,
    )

    assert entities == [{
        "name": "Job Type",
        "entity_type": "field",
        "evidence": "job type",
    }]


def test_element_name_matching_keeps_similar_fields_distinct():
    assert ui_element_name_score("Job Type", ["Job Type"]) == 1.0
    assert ui_element_name_score("Job Type", ["Job Name"]) < 0.84
    assert ui_element_name_score(
        "Job Type",
        ["PONO / Job Type / File No", "Job Type"],
    ) == 1.0


def test_element_identity_preserves_specific_multiword_labels():
    assert ui_element_name_score(
        "Quotation button",
        ["Quotation"],
    ) == 1.0
    assert ui_element_name_score(
        "Customer Name",
        ["Customer Name & Contact Info"],
    ) >= 0.84
    assert ui_element_name_score(
        "Make Round Off",
        ["Round Off"],
    ) < 0.84
    assert ui_element_name_score(
        "Other GST %",
        ["GST%"],
    ) < 0.84
    assert ui_element_name_score(
        "Payment Terms",
        ["Terms & Conditions Tab"],
    ) < 0.84
    assert ui_element_name_score(
        "Quotation button",
        ["Quotation (copy icon)"],
    ) == 0.96
    assert ui_element_name_score(
        "Quotation copy icon",
        ["Quotation (copy icon)"],
    ) == 1.0
    assert ui_element_name_score(
        "Quotation copy icon",
        ["Quotation (navigation button)"],
    ) < 0.84


def test_semantic_candidates_cannot_drop_requested_specificity():
    assert not ui_element_identity_compatible(
        "Make Round Off",
        ["Round Off"],
    )
    assert not ui_element_identity_compatible(
        "Other GST %",
        ["GST%"],
    )
    assert not ui_element_identity_compatible(
        "Payment Terms",
        ["Terms & Conditions Tab"],
    )
    assert ui_element_identity_compatible(
        "adress id",
        ["Address ID"],
    )


def test_ui_type_affinity_separates_controls_from_similarly_named_fields():
    assert ui_element_type_affinity(
        "Quotation button",
        ["Quotation (copy icon)"],
    ) == 1.0
    assert ui_element_type_affinity(
        "Quotation button",
        ["Quotation (navigation button)"],
    ) == 1.0
    assert ui_element_type_affinity(
        "Quotation button",
        ["Quotation No"],
    ) == 0.5


def test_ui_element_variant_specificity_detects_source_qualifiers():
    assert ui_element_variant_specificity(
        "Quotation button",
        ["Quotation (copy icon)"],
    ) == 1
    assert ui_element_variant_specificity(
        "Quotation button",
        ["Quotation (navigation button)"],
    ) == 1
    assert ui_element_variant_specificity(
        "Quotation button",
        ["Quotation button"],
    ) == 0


def test_requested_entities_drop_suffix_nested_in_compound_control():
    query = (
        "what is the use of direct sales order and sales order with "
        "delivery note button in the sales invoice form"
    )

    entities = normalize_requested_entities(
        [
            {
                "name": "Direct Sales Order",
                "entity_type": "button",
                "evidence": "direct sales order",
            },
            {
                "name": "Sales Order With Delivery Note",
                "entity_type": "button",
                "evidence": "sales order with delivery note button",
            },
            {
                "name": "Delivery Note Button",
                "entity_type": "button",
                "evidence": "delivery note button",
            },
        ],
        query,
    )

    assert [entity["name"] for entity in entities] == [
        "Direct Sales Order",
        "Sales Order With Delivery Note",
    ]


def test_requested_entities_keep_separately_named_nested_control():
    query = (
        "explain the sales order with delivery note button and also the "
        "delivery note button"
    )

    entities = normalize_requested_entities(
        [
            {
                "name": "Sales Order With Delivery Note",
                "entity_type": "button",
                "evidence": "sales order with delivery note button",
            },
            {
                "name": "Delivery Note Button",
                "entity_type": "button",
                "evidence": "delivery note button",
            },
        ],
        query,
    )

    assert [entity["name"] for entity in entities] == [
        "Sales Order With Delivery Note",
        "Delivery Note Button",
    ]


def test_catalog_merge_does_not_restore_nested_control_fragment():
    query = (
        "what is the use of direct sales order and sales order with "
        "delivery note button in the sales invoice form"
    )
    planned = [
        {
            "name": "Direct Sales Order",
            "entity_type": "button",
            "evidence": "direct sales order",
        },
        {
            "name": "Sales Order With Delivery Note",
            "entity_type": "button",
            "evidence": "sales order with delivery note button",
        },
    ]
    catalog = requested_entities_from_catalog(
        query,
        [
            {"aliases": ["Direct Sales Order"]},
            {"aliases": ["Sales Order With Delivery Note"]},
            {"aliases": ["Delivery Note Button"]},
        ],
    )

    merged = merge_requested_entities(query, planned, catalog)

    assert [entity["name"] for entity in merged] == [
        "Direct Sales Order",
        "Sales Order With Delivery Note",
    ]


def test_catalog_fallback_recovers_only_exact_multiword_mentions():
    entities = requested_entities_from_catalog(
        "explain job type and site location in that form",
        [
            {"aliases": ["Job Type"]},
            {"aliases": ["Site Location"]},
            {"aliases": ["Save"]},
        ],
    )

    assert [entity["name"] for entity in entities] == [
        "Job Type",
        "Site Location",
    ]


def test_catalog_fallback_splits_adjacent_known_controls_without_commas():
    facts = extract_documented_ui_elements(
        """
- Distribution: Opens distribution details for the current record.
- Sales Order (copy control): Opens saved Sales Orders.
- Sales Invoice (navigation control): Opens the Sales Invoice form.
"""
    )

    entities = requested_entities_from_catalog(
        (
            "what is the use of distribution sales order and sales invoice "
            "button in that"
        ),
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in entities] == [
        "Distribution",
        "Sales Order",
        "Sales Invoice",
    ]


def test_scoped_catalog_fallback_recovers_independent_single_word_control():
    query = (
        "explain save save and print save draft distribution and "
        "discount with g.total buttons"
    )

    entities = requested_entities_from_catalog(
        query,
        [
            {"aliases": ["Save"]},
            {"aliases": ["Save & Print"]},
            {"aliases": ["Save Draft"]},
            {"aliases": ["Distribution"]},
            {
                "aliases": [
                    "Discount With G.Total",
                    "Discount With Gross Total",
                ],
            },
        ],
        allow_single_token=True,
    )

    assert [entity["name"] for entity in entities] == [
        "Save",
        "Save & Print",
        "Save Draft",
        "Distribution",
        "Discount With G.Total",
    ]


def test_scoped_catalog_fallback_drops_single_word_inside_compound_control():
    entities = requested_entities_from_catalog(
        "what does save draft do",
        [
            {"aliases": ["Save"]},
            {"aliases": ["Save Draft"]},
        ],
        allow_single_token=True,
    )

    assert [entity["name"] for entity in entities] == ["Save Draft"]


def test_catalog_recovers_typo_inside_compound_control_without_expanding_neighbor():
    query = (
        "what is the use of distribution and discoumt with g.total "
        "and trading invoice buttons in that"
    )
    facts = extract_documented_ui_elements(
        """
- Distribution: Opens distribution details for the current record.
- Discount With G.Total: Applies a discount against the gross total.
- Trading Invoice: Copies a selected trading invoice into the form.
"""
    )

    entities = requested_entities_from_catalog(
        query,
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in entities] == [
        "Distribution",
        "Discount With G.Total",
        "Trading Invoice",
    ]
    assert entities[1]["evidence"] == "discoumt with g.total"


def test_catalog_recovery_replaces_typo_fragments_from_planner():
    query = (
        "what is the use of distribution and discoumt with g.total "
        "and trading invoice buttons in that"
    )
    planned = [
        {
            "name": "distribution",
            "entity_type": "button",
            "evidence": "distribution",
        },
        {
            "name": "discoumt",
            "entity_type": "unknown",
            "evidence": "discoumt",
        },
        {
            "name": "g.total",
            "entity_type": "unknown",
            "evidence": "g.total",
        },
        {
            "name": "trading invoice buttons",
            "entity_type": "button",
            "evidence": "trading invoice buttons",
        },
    ]
    facts = extract_documented_ui_elements(
        """
- Distribution: Opens distribution details for the current record.
- Discount With G.Total: Applies a discount against the gross total.
- Trading Invoice: Copies a selected trading invoice into the form.
"""
    )
    catalog = requested_entities_from_catalog(
        query,
        facts,
        allow_single_token=True,
    )

    merged = merge_requested_entities(query, planned, catalog)

    assert [entity["name"] for entity in merged] == [
        "Distribution",
        "Discount With G.Total",
        "Trading Invoice",
    ]


def test_catalog_recovery_splits_planner_phrase_that_merges_adjacent_controls():
    query = (
        "what is the use of distribution and discoumt with g.total "
        "and trading invoice buttons in that"
    )
    planned = [
        {
            "name": "Distribution and Discount",
            "entity_type": "button",
            "evidence": "distribution and discoumt",
        },
        {
            "name": "Discount With G.Total",
            "entity_type": "button",
            "evidence": "discoumt with g.total",
        },
        {
            "name": "Trading Invoice",
            "entity_type": "button",
            "evidence": "trading invoice buttons",
        },
    ]
    facts = extract_documented_ui_elements(
        """
- Distribution: Opens distribution details for the current record.
- Discount With G.Total: Applies a discount against the gross total.
- Trading Invoice: Copies a selected trading invoice into the form.
"""
    )
    catalog = requested_entities_from_catalog(
        query,
        facts,
        allow_single_token=True,
    )

    merged = merge_requested_entities(query, planned, catalog)

    assert [entity["name"] for entity in merged] == [
        "Distribution",
        "Discount With G.Total",
        "Trading Invoice",
    ]


def test_fuzzy_catalog_recovery_does_not_expand_short_exact_control():
    facts = extract_documented_ui_elements(
        """
- Distribution: Opens distribution details for the current record.
- Distribution With G.Total: Performs a different documented action.
"""
    )

    entities = requested_entities_from_catalog(
        "what is the use of distribution",
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in entities] == ["Distribution"]


def test_catalog_fallback_ignores_punctuation_spacing():
    entities = requested_entities_from_catalog(
        "explain other gst% and total charges",
        [
            {"aliases": ["Other GST %"]},
            {"aliases": ["Total Charges"]},
        ],
    )

    assert [entity["name"] for entity in entities] == [
        "Other GST %",
        "Total Charges",
    ]
    assert entities[0]["evidence"] == "other gst%"


def test_catalog_augments_partial_plan_and_replaces_fragments():
    query = (
        "Explain address id, order type, and gst enable "
        "in this form"
    )
    planned = [
        {
            "name": "Address",
            "entity_type": "field",
            "evidence": "address",
        },
        {
            "name": "ID",
            "entity_type": "field",
            "evidence": "id",
        },
    ]
    catalog = [
        {
            "name": "Address ID",
            "entity_type": "ui_element",
            "evidence": "address id",
        },
        {
            "name": "Order Type",
            "entity_type": "ui_element",
            "evidence": "order type",
        },
        {
            "name": "GST Enable",
            "entity_type": "ui_element",
            "evidence": "gst enable",
        },
    ]

    merged = merge_requested_entities(query, planned, catalog)

    assert [entity["name"] for entity in merged] == [
        "Address ID",
        "Order Type",
        "GST Enable",
    ]


def test_catalog_replaces_planner_phrases_split_across_adjacent_controls():
    query = (
        "what is the use of show type commission considerable "
        "create receipt and gst enable button"
    )
    planned = [
        {
            "name": "show type commission",
            "entity_type": "unknown",
            "evidence": "show type commission",
        },
        {
            "name": "considerable create receipt",
            "entity_type": "unknown",
            "evidence": "considerable create receipt",
        },
        {
            "name": "gst enable button",
            "entity_type": "button",
            "evidence": "gst enable button",
        },
    ]
    facts = extract_documented_ui_elements(
        """
- Show Type toggle: Shows or hides item type details.
- Commission Considerable toggle: Includes the invoice in commission calculations.
- Create Receipt toggle: Enables receipt creation.
- GST Enable toggle: Enables GST calculations.
"""
    )
    catalog = requested_entities_from_catalog(query, facts)

    merged = merge_requested_entities(query, planned, catalog)

    assert [entity["name"] for entity in merged] == [
        "Show Type",
        "Commission Considerable",
        "Create Receipt",
        "GST Enable",
    ]


def test_ampersand_label_matches_spoken_and_wording():
    facts = extract_documented_ui_elements(
        "- Save & Print: Saves and opens the printable document."
    )
    catalog = requested_entities_from_catalog(
        "what is the use of save and print",
        facts,
    )

    assert catalog == [{
        "name": "Save & Print",
        "entity_type": "ui_element",
        "evidence": "save and print",
    }]


def test_receipt_labels_are_recovered_without_a_comma_separator():
    facts = extract_documented_ui_elements(
        """
- Document Type: Selects the receipt document classification.
- Manual Receipt No: Records an external or preprinted receipt number.
"""
    )
    catalog = requested_entities_from_catalog(
        (
            "what is the use of document type label and manual receipt no "
            "label in that related to the receipt form"
        ),
        facts,
    )

    assert [entity["name"] for entity in catalog] == [
        "Document Type",
        "Manual Receipt No",
    ]


def test_catalog_does_not_recover_field_from_named_form_scope():
    facts = extract_documented_ui_elements(
        """
- Code: Opens product or service selection lookup.
- Description: Captures or displays the line item description.
- GST Amount: Displays GST amount for the line item.
- Credit No: Captures or displays the manual credit note number.
"""
    )
    catalog = requested_entities_from_catalog(
        (
            "so waht is this column headers displays code description "
            "gst amount in the manual credit note form"
        ),
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == [
        "Code",
        "Description",
        "GST Amount",
    ]


def test_planner_entities_do_not_use_named_form_scope_as_evidence():
    entities = normalize_requested_entities(
        [
            {
                "name": "Code",
                "entity_type": "column",
                "evidence": "code",
            },
            {
                "name": "Credit No",
                "entity_type": "field",
                "evidence": "credit",
            },
        ],
        (
            "so waht is this column headers displays code description "
            "gst amount in the manual credit note form"
        ),
    )

    assert [entity["name"] for entity in entities] == ["Code"]


def test_joined_multiword_label_matches_documented_catalog_alias():
    facts = extract_documented_ui_elements(
        "- Add Product: Opens the Add New Product screen."
    )
    catalog = requested_entities_from_catalog(
        "what does this addproduct button do",
        facts,
        allow_single_token=True,
    )

    assert catalog == [{
        "name": "Add Product",
        "entity_type": "ui_element",
        "evidence": "addproduct",
    }]


def test_inline_emphasized_definition_is_recovered_from_pdf_text():
    facts = extract_documented_ui_elements(
        (
            "**bar**, make it easy to filter products. "
            "**Add Product:** Add a new product entry.\n"
            "   - **Add Group:** Create and manage product groups.\n"
            "   - **Edit:** Modify existing product details."
        )
    )

    assert [
        fact["canonical_name"]
        for fact in facts
    ] == ["Add Product", "Add Group", "Edit"]


def test_definition_extraction_stops_at_metadata_and_section_boundaries():
    facts = extract_documented_ui_elements(
        """
• Search All: Searches across the displayed unit-of-measure records.
[MODULE: UNIT OF MEASURE | SECTION: LIST | TOPIC: FIELD DESCRIPTION]
UNIT OF MEASURE - LIST FIELDS AND ROW ACTIONS
• Edit: Opens the selected unit-of-measure record for modification.
Add Unit Of Measure
Image 26:2 - Add Unit of Measure
"""
    )

    assert facts == [
        {
            "canonical_name": "Search All",
            "description": (
                "Searches across the displayed unit-of-measure records."
            ),
            "aliases": ["Search All"],
            "entity_type": "ui_element",
        },
        {
            "canonical_name": "Edit",
            "description": (
                "Opens the selected unit-of-measure record for modification."
            ),
            "aliases": ["Edit"],
            "entity_type": "ui_element",
        },
    ]


def test_catalog_prefers_complete_control_name_over_nested_field_name():
    facts = extract_documented_ui_elements(
        """
- Discount With G.Total / Discount With Gross Total: Applies an overall discount.
- Gross Total: Displays the gross amount.
"""
    )
    catalog = requested_entities_from_catalog(
        "explain discount with gross total",
        facts,
    )

    assert catalog == [{
        "name": "Discount With Gross Total",
        "entity_type": "ui_element",
        "evidence": "discount with gross total",
    }]


def test_discount_g_total_abbreviation_does_not_match_net_total_toggle():
    facts = extract_documented_ui_elements(
        """
- Discount With G.Total: Applies the overall discount against Gross Total.
- Discount With Gross Total: Same as Discount With G.Total.
- Discount With NetTotal: Applies the overall discount against Net Total.
- Discount With Net Total: Same as Discount With NetTotal.
"""
    )
    catalog = requested_entities_from_catalog(
        "what is this discount with g.total button do",
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == ["Discount With G.Total"]


def test_catalog_recovery_collapses_same_span_synonyms_to_user_wording():
    facts = extract_documented_ui_elements(
        """
- Discount With G.Total: Applies the overall discount against Gross Total.
- Discount With Gross Total: Same as Discount With G.Total.
"""
    )
    catalog = requested_entities_from_catalog(
        "what is the use of discount with g.total button in the quotation form",
        facts,
        allow_single_token=True,
    )

    assert catalog == [{
        "name": "Discount With G.Total",
        "entity_type": "ui_element",
        "evidence": "discount with g.total",
    }]


def test_discount_net_total_does_not_match_g_total_toggle():
    facts = extract_documented_ui_elements(
        """
- Discount With G.Total: Applies the overall discount against Gross Total.
- Discount With Gross Total: Same as Discount With G.Total.
- Discount With NetTotal: Applies the overall discount against Net Total.
- Discount With Net Total: Same as Discount With NetTotal.
"""
    )
    catalog = requested_entities_from_catalog(
        "what is this discount with net total button do",
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == ["Discount With Net Total"]


def test_plain_definition_lines_recover_discount_nettotal_toggle():
    facts = extract_documented_ui_elements(
        """
[MODULE: MANUAL INVOICE | SECTION: HEADER | TOPIC: FIELD DESCRIPTION]
MANUAL INVOICE - HEADER SECTION
Purpose: The Manual Invoice module is used to create invoices manually.
Discount With G.Total: Toggle button state that applies or recalculates the overall discount against Gross Total.
Discount With Gross Total: Same discount toggle as Discount With G.Total; applies or recalculates the overall discount against Gross Total.
Discount With NetTotal: Toggle button state shown after switching the discount basis to Net Total; applies or recalculates the overall discount against Net Total.
Discount With Net Total: Same discount toggle as Discount With NetTotal; applies or recalculates the overall discount against Net Total.
Invoice No: Unique identifier for the invoice.
"""
    )

    assert "Purpose" not in [fact["canonical_name"] for fact in facts]
    catalog = requested_entities_from_catalog(
        "what is the use of discount with nettotal button",
        facts,
        allow_single_token=True,
    )

    assert [entity["name"] for entity in catalog] == [
        "Discount With Net Total",
    ]


def test_merge_collapses_spacing_variants_and_ui_suffix_duplicate():
    query = "what is the use of discount with nettotal button"
    planned = [{
        "name": "discount with nettotal button",
        "entity_type": "button",
        "evidence": "discount with nettotal button",
    }]
    catalog = [
        {
            "name": "Discount With Net Total",
            "entity_type": "ui_element",
            "evidence": "discount with nettotal",
        },
        {
            "name": "Discount With NetTotal",
            "entity_type": "ui_element",
            "evidence": "discount with nettotal button",
        },
    ]

    merged = merge_requested_entities(query, planned, catalog)

    assert len(merged) == 1
    assert merged[0]["name"] == "Discount With NetTotal"
