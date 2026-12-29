# Automated Document Segmentation & Recursive Slip Splitting

This repository contains a robust Deep Learning pipeline designed to detect, segment, and crop individual payment slips from a composite image. Developed as part of a Deep Learning quiz, this tool handles complex scenarios including variable lighting, scanner margins, and vertically stacked receipts.

## 🚀 Key Features

* **Adaptive Preprocessing:** Automatically removes scanner frame margins (Top: 22px, Bottom: 33px, Right: 16px, Left: 26px) to eliminate boundary noise.
* **Morphological Continuity:** Employs a tall vertical kernel ($120 \times 1$) and Canny Edge Detection to bridge text gaps within a single receipt, ensuring unified segmentation.
* **Recursive Sobel Splitting:** For "Mega-Slips" (stacked receipts exceeding 1100px in height), the model applies a **Horizontal Sobel Operator** to generate a gradient projection profile.
* **Multi-Slip Decomposition:** The algorithm recursively identifies "valleys" (regions of low horizontal intensity) to cleanly separate stacked receipts.

## 📸 Evaluation & Results

The system generates a `required_Output_img.jpg` file to provide visual proof of the detection logic.

### **Detection Map**
![Annotated Evaluation](required_Output_img.jpg)

* **Green Boxes:** Successfully detected standard slips.
* **Cyan Boxes:** Slips identified and separated via the Recursive Sobel Splitting module.

## 🛠️ Installation & Usage


1. **Install requirements**:
    ```bash
    pip install opencv-python numpy notebook
    ```

2. **Run the notebook** from inside the `Quiz_02` folder:
    ```bash
    jupyter notebook Deep_Learning.ipynb
    ```
    Run all cells in order. The first crops `input_image.jpeg`; the last splits the slips into `output_slips/`.

## 📝 Technical Implementation Details

| Module | Technique | Purpose |
| :--- | :--- | :--- |
| **Preprocessing** | Coordinate Cropping | Scanner border removal |
| **Segmentation** | Morphological Closing | Bridging horizontal text gaps |
| **Analysis** | Horizontal Sobel | Finding cutting points in tall blocks |
| **Recursion** | Depth-First Search | Splitting $N$ number of stacked slips |

---

## 👤 Author
**Hammad Ahmed**

**Roll No:** 2023-SE-01  
