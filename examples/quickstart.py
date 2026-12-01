from midmind import RAGPromptBuilder, autoragx
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# One line: folder + question -> grounded prompt
print(autoragx(str(DATA), "What is artificial intelligence?"))

print("\n" + "=" * 60 + "\n")

# Full control
rag = RAGPromptBuilder.from_folder(str(DATA), chunk_size=500, overlap=50)
for chunk in rag.retrieve("human intelligence machines", top_k=3):
    print(chunk)
print(rag.build_messages("What is artificial intelligence?", template="qa"))
