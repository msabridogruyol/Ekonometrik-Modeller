# Ekonometrik Test Paketi

**Kullanmak için:** https://msabridogruyol.com/araclar/ekonometrik-test-paketi/

Zaman serisi verisinde 25 ekonometrik testi tek arayüzde çalıştıran ve sonuçları Türkçe yorumlayan araç.
Araç doğrudan tarayıcıda çalışır (Pyodide + stlite); veriler cihazdan çıkmaz, kurulum gerekmez.

| Kategori | Testler |
|---|---|
| Durağanlık | ADF, Phillips-Perron, KPSS, DF-GLS, Zivot-Andrews, Fourier ADF/KPSS |
| Nedensellik | Granger, Toda-Yamamoto, Hsiao, Engle-Granger ECM, Breitung-Candelon |
| Eşbütünleşme | Engle-Granger, Johansen, Phillips-Ouliaris, Gregory-Hansen, ARDL sınır testi |
| Tahmin | ARIMA/SARIMA, VAR, VECM, ARCH/GARCH |
| Panel | Levin-Lin-Chu, Im-Pesaran-Shin, Fisher-ADF, Pedroni, Kao |

**Veri biçimi:** Excel (.xlsx) ya da CSV; ilk sütun dönem, diğer sütunlar seriler. Türkçe ondalık virgül desteklenir.
Uygulamadaki "Örnek veriyle dene" düğmesi yapay bir örnek veri seti açar.

## Yerelde çalıştırma

    pip install -r requirements.txt
    streamlit run app.py

## Dosyalar

- `app.py` — uygulama
- `ortak.py` — veri okuma, örnek veri, alt bilgi
- `arsiv/ilk_surum_menu.py` — ilk komut satırı sürümü (kullanılmıyor)

Sitede yayınlanan sürüm `msabridogruyol.github.io` deposundaki `araclar/ekonometrik-test-paketi/app/` klasöründedir; bu depo onunla aynı tutulur.

© Mustafa Sabri Doğruyol · https://msabridogruyol.com
