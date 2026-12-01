# Vector Database untuk Production RAG

Sistem tanya jawab (RAG) di atas **dokumentasi Hugging Face Diffusers**: chunking, embedding lokal, penyimpanan di Chroma dengan metadata, retriever LangChain, hybrid search (dense + BM25), evaluasi dengan golden set, dan rencana production (kapasitas, monitoring, scaling).

Proyek ini dikerjakan sebagai tugas DSML43 Day Extra Class 8, lalu dirapikan sebagai portofolio.

## Ringkasan hasil

Evaluasi memakai 20 pertanyaan uji dengan satu halaman acuan per pertanyaan.

| Konfigurasi | Hit@5 | MRR | Latensi p50 |
| --- | --- | --- | --- |
| Dense, chunk 800/100 (baseline) | 0,75 | 0,618 | sekitar 24 ms |
| Sparse (BM25) | 0,70 | 0,497 | sekitar 7 ms |
| Hybrid alpha 0,5 | 0,90 | 0,702 | sekitar 32 ms |
| Hybrid alpha 0,7 (rekomendasi) | 0,90 | 0,714 | sekitar 32 ms |
| Dense, HNSW M=32, efSearch=100 | 0,85 | 0,718 | sekitar 23 ms |

Temuan utama:

* Hybrid search menaikkan hit@5 dari 0,75 ke 0,90, tetapi tidak selalu menang: pada beberapa pertanyaan ia menurunkan peringkat halaman yang sudah benar.
* Ukuran chunk 800/100 paling seimbang. Chunk 400/50 menghasilkan hit@5 0,80 dan chunk 1200/150 menghasilkan 0,85.
* Kualitas chunk menentukan kualitas jawaban: chunk yang hanya berisi label gambar bisa merebut slot konteks.
* Menaikkan k dari 5 ke 10 menaikkan hit@k ke 0,95, tetapi menggandakan token prompt.

Angka latensi diukur di CPU Google Colab dan bisa bergeser beberapa milidetik antar proses.

## Isi proyek

* Dataset: 100 halaman dokumentasi Diffusers (folder `api` tidak dipakai), diubah menjadi 1.619 chunk.
* Pipeline: pembersihan Markdown, `RecursiveCharacterTextSplitter` (800 karakter, overlap 100), embedding `sentence-transformers/all-MiniLM-L6-v2` (384 dimensi), Chroma dengan HNSW dan jarak cosine.
* Hybrid search: dense + BM25 digabung dengan Reciprocal Rank Fusion.
* Evaluasi: hit@k, MRR, latensi p50 dan p95, analisis kegagalan per pertanyaan.
* Eksperimen: ukuran chunk, parameter HNSW, bobot alpha, jumlah dokumen k, dan kombinasinya.
* Perbandingan indexing: Flat, HNSW, dan IVF (FAISS) dengan recall dan latensi.
* Production: estimasi kapasitas, monitoring (latensi, jarak top 1, biaya), dan strategi scaling.
* LLM dengan **auto fallback**: Groq, lalu Gemini, lalu OpenAI, dengan perkiraan token, cache jawaban, dan jawaban ekstraktif jika semua API gagal.

## Struktur repo

```text
.
├── Assignment_DayEC8_Vector_DB_Production_RAG_Lengkap.ipynb
├── README.md
├── .env.example
└── .gitignore
```

## Cara menjalankan

Direkomendasikan di Google Colab.

1. Unggah notebook ke Colab.
2. Simpan API key di menu **Secrets** (ikon kunci) dengan nama `GROQ_API_KEY`, `GEMINI_API_KEY`, dan `OPENAI_API_KEY`, lalu aktifkan akses notebook. Tidak semua key wajib ada: provider tanpa key dilewati otomatis. Tanpa key sama sekali, notebook tetap berjalan dengan jawaban ekstraktif.
3. Jalankan semua sel dari atas. Embedding pertama memakan beberapa menit di CPU, lalu vektor disimpan di folder `cache`.

Untuk menjalankan lokal:

```bash
pip install langchain-chroma langchain-huggingface langchain-text-splitters langchain-openai \
  chromadb sentence-transformers rank-bm25 faiss-cpu pandas matplotlib python-dotenv
cp .env.example .env     # isi key di file .env
jupyter notebook
```

Contoh `.env.example`:

```text
GROQ_API_KEY=
GEMINI_API_KEY=
OPENAI_API_KEY=
```

Pastikan `.env` masuk ke `.gitignore`. **Jangan pernah menulis API key langsung di notebook atau meng-commit-nya.**

## Keterbatasan

* Golden set hanya 20 pertanyaan, sehingga satu pertanyaan bernilai 0,05 pada hit@5.
* Model embedding MiniLM hanya untuk bahasa Inggris dan tidak khusus untuk kode.
* Hit@k diukur pada level halaman, dan kualitas jawaban LLM belum dievaluasi secara kuantitatif.
* Nama model dan batas token provider LLM adalah perkiraan dan bisa berubah.

## Rencana pengembangan

* Menambahkan judul halaman di awal setiap chunk dan membuang chunk yang tidak informatif.
* Menambahkan reranker cross encoder untuk kandidat teratas.
* Mengevaluasi faithfulness jawaban LLM.
* Migrasi ke Qdrant atau Pinecone saat data melewati sekitar satu juta chunk.

## Sumber data

Dokumentasi diambil dari repositori publik [huggingface/diffusers](https://github.com/huggingface/diffusers) (folder `docs/source/en`), yang juga tersedia di [huggingface.co/docs/diffusers](https://huggingface.co/docs/diffusers). Seluruh hak atas dokumentasi tetap milik pemiliknya.


