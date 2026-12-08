from personal_ai_assistant.integrations.mcp.server import add_numbers, analyze_text, project_description, review_code

def test_add():
    assert add_numbers(2, 3) == 5

def test_analyze():
    assert analyze_text("hello world") == {"characters": 11, "words": 2}

def test_resource():
    assert project_description() == "Personal AI Assistant"

def test_prompt():
    assert "x = 1" in review_code("x = 1")
