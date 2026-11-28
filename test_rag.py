from rag import retrieve, chunks, generate
assert len(chunks()) == 15
for q,expected in [("What is the application deadline?","admissions:2"),("How many books may students borrow?","library:2"),("What GPA is required for merit scholarships?","scholarships:1")]:
    hits=retrieve(q,1)
    assert hits and hits[0][0]==expected,(q,hits)
    assert expected in generate(q,hits,"extractive")
assert not retrieve("zzzzzzzz",2)
print("All retrieval tests passed.")
