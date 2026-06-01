from parser import extract_text_from_pdf, extract_images_from_pdf

from embeddings import (
    prepare_documents,
    create_embeddings,
    build_faiss_index,
    search_documents
)

from rag import generate_rag_response

from PIL import Image


pdf_path = "sample.pdf"


print("\nProcessing PDF...\n")

text = extract_text_from_pdf(pdf_path)

image_paths = extract_images_from_pdf(pdf_path)

documents, metadata = prepare_documents(
    text,
    image_paths
)

print("Creating embeddings...\n")

embeddings = create_embeddings(documents)

print("Building FAISS index...\n")

index = build_faiss_index(embeddings)

print("RAG Pipeline Ready!\n")


while True:

    query = input(
        "Ask Question (type 'exit' to stop): "
    )

    if query.lower() == "exit":
        break

    print("\nSearching relevant content...\n")

    retrieved_docs = search_documents(
        query=query,
        index=index,
        metadata=metadata,
        top_k=5
    )

    print("Retrieved Documents:\n")

    for doc in retrieved_docs:

        print("=" * 60)

        print(doc)

    image_found = False

    for doc in retrieved_docs:

        if doc["type"] == "image":

            image_found = True

            image_path = doc["image_path"]

            print(
                f"\nOpening image: {image_path}\n"
            )

            try:

                img = Image.open(
                    image_path
                )

                img.show()

            except Exception as e:

                print(
                    f"Could not open image: {e}"
                )

            break

    if not image_found:

        print(
            "\nGenerating LLM Response...\n"
        )

        response = generate_rag_response(
            query,
            retrieved_docs
        )

        print("\nFINAL ANSWER:\n")

        print(response)

    print(
        "\n" + "=" * 80 + "\n"
    )