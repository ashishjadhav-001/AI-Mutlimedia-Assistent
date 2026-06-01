import fitz
import os


def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)

    full_text = ""

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        full_text += f"\n--- PAGE {page_num + 1} ---\n"
        full_text += text

    return full_text


def extract_images_from_pdf(pdf_path, output_folder="extracted_images"):
    os.makedirs(output_folder, exist_ok=True)

    doc = fitz.open(pdf_path)

    image_paths = []

    for page_index in range(len(doc)):
        page = doc[page_index]

        images = page.get_images(full=True)

        for image_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)

            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            image_name = f"page_{page_index+1}_{image_index}.{image_ext}"
            image_path = os.path.join(output_folder, image_name)

            with open(image_path, "wb") as f:
                f.write(image_bytes)

            image_paths.append(image_path)

    return image_paths