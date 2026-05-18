# Document Scanner

Bu proje, fotograftaki kagidi otomatik bulur, arka plani temizler, perspektifi duzeltir
ve ciktiyi taranmis belge gorunumune getirir.

## Ozellikler

- JPG/PNG belge fotografi yukleme
- Otomatik kagit siniri tespiti
- Arka plan kaldirma ve perspektif duzeltme
- Siyah-beyaz tarama veya renkli iyilestirme
- Streamlit arayuzu

## Kurulum

```bash
pip install -r requirements.txt
```

## Calistirma

```bash
python -m streamlit run app.py
```

## Klasor Yapisi

```text
doc-scanner-main/
  app.py
  scanner.py
  evaluate.py
  generate_test_images.py
  requirements.txt
  README.md
  .gitignore
  images/
    input/
    ground_truth/
  results/
    results.json
    scan_*.jpg
    before_after.png
    blur_comparison.png
    canny_comparison.png
    metrics_chart.png
    pipeline_steps.png
```

## Kisa Akis

1. Kullanici fotograf yukler.
2. Kagit konturu bulunur.
3. Perspektif duzeltilir ve sadece kagit kirpilir.
4. Yazi ve belge kontrasti iyilestirilir.
5. Sonuc indirilebilir olarak sunulur.
