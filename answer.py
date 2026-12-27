import ollama
from retrieve import search   # must match your retrieval file's name

question = input("Question: ")

context = ""
for score, c in search(question):
    context += f"[page {c['page']}] {c['text']}\n\n"

prompt = f"""You are a study assistant. Read the context and answer the question.
Explain the reason in 2 to 3 sentences, using facts from the context.
The wording in the context may differ from the question.
Only if the context is about a different topic, reply "I don't know".

Context:
{context}
Question: {question}"""

for score, c in search(question):
    print(f"\n--- page {c['page']} | score {score:.2f} ---\n{c['text']}")

reply = ollama.chat(model="llama3.2:3b",
                    messages=[{"role": "user", "content": prompt}])
print(reply["message"]["content"])