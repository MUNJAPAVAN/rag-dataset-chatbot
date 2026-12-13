# Test Report: RAG Dataset Chatbot

Date: 2026-12-13  
Dataset: data/college_faq.csv (Sunrise Institute of Technology FAQ, 37 clean records)  
Embeddings: all-MiniLM-L6-v2 | Vector store: FAISS | LLM: Qwen2.5-1.5B-Instruct (local, via Hugging Face transformers)  
Retrieval: top-3, similarity threshold 0.25, plus a per-record answerability check

**Result: 15 of 15 tests passed.**

| # | Type | Question | Expected | Actual answer | Grounded? | Status |
|---|------|----------|----------|---------------|-----------|--------|
| 1 | Factual | What courses are available? | Answer containing: B.Tech, MBA, MCA | SIT offers B.Tech, MBA, and MCA programs. | Yes (from retrieved records) | Pass |
| 2 | Factual | What is the admission process for B.Tech? | Answer containing: entrance, counselling | Students must qualify through the state entrance examination, attend counselling, and complete document verification. | Yes (from retrieved records) | Pass |
| 3 | Factual | What is the eligibility for MBA? | Answer containing: 50%, entrance | Candidates need a bachelor's degree with at least 50% marks and a valid MBA entrance score. | Yes (from retrieved records) | Pass |
| 4 | Factual | Does the college provide hostel facilities? | Answer containing: hostels | Yes, separate hostels are available for boys and girls. | Yes (from retrieved records) | Pass |
| 5 | Factual | What are the library timings? | Answer containing: 8:30 | The library is open from 8:30 AM to 8:00 PM, Monday to Saturday. | Yes (from retrieved records) | Pass |
| 6 | Paraphrased | Which programs can students study? | Answer containing: B.Tech, MBA | B.Tech, MBA, and MCA programs are available. | Yes (from retrieved records) | Pass |
| 7 | Paraphrased | Does the institution help students find jobs? | Answer containing: placement | Yes, the placement cell helps students find internships during their final year. | Yes (from retrieved records) | Pass |
| 8 | Paraphrased | How long does the B.Tech degree take? | Answer containing: 4 years | The B.Tech program takes 4 years. | Yes (from retrieved records) | Pass |
| 9 | Paraphrased | Is there internet access on campus? | Answer containing: Wi-Fi | Yes, Wi-Fi is available across the campus. | Yes (from retrieved records) | Pass |
| 10 | Paraphrased | How do I get in touch with the admissions office? | Answer containing: admissions@sit.example.edu | Email admissions@sit.example.edu or call 040-0000-0000. | Yes (from retrieved records) | Pass |
| 11 | Out-of-dataset | What is the weather today? | Fallback message (information not in dataset) | I could not find this information in the provided dataset. | Yes (refused correctly) | Pass |
| 12 | Out-of-dataset | What is the hostel fee? | Fallback message (information not in dataset) | I could not find this information in the provided dataset. | Yes (refused correctly) | Pass |
| 13 | Out-of-dataset | Does the college offer scholarships? | Fallback message (information not in dataset) | I could not find this information in the provided dataset. | Yes (refused correctly) | Pass |
| 14 | Out-of-dataset | Who is the principal of the college? | Fallback message (information not in dataset) | I could not find this information in the provided dataset. | Yes (refused correctly) | Pass |
| 15 | Out-of-dataset | What is the highest package offered? | Fallback message (information not in dataset) | I could not find this information in the provided dataset. | Yes (refused correctly) | Pass |
