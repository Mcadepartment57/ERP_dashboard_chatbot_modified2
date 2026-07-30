from db.chat_repository import build_response_metadata, parse_response_metadata


def test_response_metadata_round_trip_preserves_pdf_render_contract():
    images = [{"path": "../Images/chatbotimages/page_39_img_1.png", "content_hash": "abc"}]
    controls = [{"label": "Sales Order", "icon": "copy", "kind": "workflow_action"}]
    actions = [{
        "type": "erp_screen",
        "screen_name": "SALES ORDER",
        "menu_name": "Sales / Rental Order",
        "screen_aliases": ["Sales / Rental Order"],
        "open_in": "new_tab",
    }]

    stored = build_response_metadata(images, controls, actions)

    assert parse_response_metadata(stored) == {
        "pdf_images": images,
        "ui_controls": controls,
        "navigation_actions": actions,
    }


def test_invalid_response_metadata_fails_closed():
    assert parse_response_metadata("not-json") == {
        "pdf_images": [],
        "ui_controls": [],
        "navigation_actions": [],
    }


def test_legacy_response_metadata_remains_readable():
    assert parse_response_metadata({
        "version": 1,
        "pdf_images": [{"path": "/pdf-images/old.png"}],
        "ui_controls": [],
    }) == {
        "pdf_images": [{"path": "/pdf-images/old.png"}],
        "ui_controls": [],
        "navigation_actions": [],
    }
