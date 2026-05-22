from src.preprocessing import clean_text

def test_clean_text():
    """
    Test that clean_text removes special characters, emails, URLs, numbers,
    and extra spaces, and converts to lowercase.
    """
    raw_text = """
    John Doe
    Python Developer
    Email: john.doe@example.com
    Phone: 123-456-7890
    Website: https://johndoe.dev
    
    Summary:
    Experienced developer with 5+ years of experience! Working with C++, Python, and SQL.
    Managed a team of 4 people.
    """
    
    cleaned = clean_text(raw_text)
    
    # 1. Check lowercase
    assert cleaned == cleaned.lower()
    
    # 2. Check email is removed
    assert "john.doe@example.com" not in cleaned
    assert "@" not in cleaned
    
    # 3. Check website URL is removed
    assert "https://johndoe.dev" not in cleaned
    assert "johndoe.dev" not in cleaned
    
    # 4. Check numbers are removed
    assert "123" not in cleaned
    assert "456" not in cleaned
    assert "7890" not in cleaned
    assert "5" not in cleaned
    assert "4" not in cleaned
    
    # 5. Check special characters are removed (except spaces)
    assert "+" not in cleaned
    assert "!" not in cleaned
    assert ":" not in cleaned
    
    # 6. Check keywords remain
    assert "python" in cleaned
    assert "developer" in cleaned
    assert "experience" in cleaned
    assert "sql" in cleaned
