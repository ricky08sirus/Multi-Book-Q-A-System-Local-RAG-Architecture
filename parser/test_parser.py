from pdf_parser import parse_pdf


result = parse_pdf("/home/ricky/projects/book_analyzer/parser/a.pdf")

print("Total Pages:", result["total_pages"])

print("\nFirst Page Preview:\n")
print(result["pages"][0]["text"][:500])
