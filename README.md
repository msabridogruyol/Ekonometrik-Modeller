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
| Panel | Levin-Lin-Chu, Im-Pesaran-Shin, Fisher-ADF, Choi Z, Pedroni grup-ADF, Kao ADF |

**Veri girişi:** Excel (.xlsx/.xls), CSV ya da doğrudan yapıştırılan tablo. Dönem sütunu otomatik tanınır; Türkçe ondalık virgül desteklenir.
Eksik değerler için ara değer ataması, seriler için log, fark ve büyüme oranı dönüşümleri seçilebilir. Panel testleri uzun biçimli veriyle (birim, dönem, değişkenler) çalışır.
Uygulamadaki örnek veri seçeneği yapay bir veri seti açar.

**Hesaplama notları:** Fourier ADF/KPSS ile panel testlerinin (IPS, LLC, Pedroni, Kao) kritik değer ve p-değerleri, gözlem sayısına göre Monte Carlo simülasyonuyla üretilir; gecikme seçimi her tekrarda yinelenir.
Granger testinde gecikme VAR bilgi kriteriyle seçilir ve durağan olmayan seriler farkı alınarak kullanılır.

## Yerelde çalıştırma

    pip install -r requirements.txt
    streamlit run app.py

## Dosyalar

- `app.py` — uygulama
- `veri.py` — veri yükleme, sütun rolleri, eksik değer ve dönüşümler
- `ekonometri.py` — Fourier, nedensellik, eşbütünleşme ve panel test hesapları
- `ortak.py` — örnek veri ve alt bilgi
- `arsiv/ilk_surum_menu.py` — ilk komut satırı sürümü (kullanılmıyor)

Sitede yayınlanan sürüm `msabridogruyol.github.io` deposundaki `araclar/ekonometrik-test-paketi/app/` klasöründedir; bu depo onunla aynı tutulur.

© Mustafa Sabri Doğruyol · https://msabridogruyol.com
