# SDD-RT-DETR-scallop-doneness-detection

🎯 Model Overview

SDD‑RT‑DETR is a lightweight, real‑time object detection model designed specifically for scallop doneness classification in an industrial shucking line. SDD-RT-DETR integrates an enhanced backbone centered on the self-developed module HierarchicalRepBlock, a frequency-domain self-attetion module AIFI-EDFFN, a neck featuring the self-developed EfficientBalanceFusion module as the feature fusion unit and the Converse2DC3 module as the feature extraction unit, and a loss function named Wise-DIoU.

Trained on a scallop doneness dataset, SDD‑RT‑DETR reliably detects and classifies shucked scallops in challenging production environments such as stacking, occlusion, and lighting variations into three categories:

Raw (under‑cooked)
Medium (properly cooked)
Cooked (over‑cooked)

This model serves as the visual perception core of a feedback temperature control system, achieving 95.5% accuracy, 93.6% recall, and 96.1% mAP50 on our scallop doneness dataset. It provides real‑time doneness information that enables automatic adjustment of the water‑bath temperature, ensuring consistent product quality while reducing manual intervention. Designed for deployment on edge‑class hardware, it achieves < 50 ms inference per image with a lightweight footprint, making it suitable for high‑speed production environments.

You can find all the improved modules in the improved_modules/ folder.


🖼️ Detection Results

<img width="312" height="236" alt="5" src="https://github.com/user-attachments/assets/f5e1b421-2e42-43b6-8911-2e28f15f091a" />

<img width="312" height="236" alt="1" src="https://github.com/user-attachments/assets/71944757-8b8f-4b88-9b9b-76851f9d2019" />

<img width="312" height="236" alt="1118" src="https://github.com/user-attachments/assets/81663287-e18e-4ecf-aea1-0680033a58e3" />



<img width="312" height="236" alt="a1" src="https://github.com/user-attachments/assets/be0c523e-23fb-47c5-abbf-ab8572fcd858" />

<img width="312" height="236" alt="a (91)" src="https://github.com/user-attachments/assets/de956de4-7dd4-4f44-b3bd-fb9444351c73" />

<img width="312" height="236" alt="9" src="https://github.com/user-attachments/assets/e5e6bc28-2b5d-4b68-9372-501f59bfc83e" />





📝 Citation

If you find this work useful, please consider citing our repository.




