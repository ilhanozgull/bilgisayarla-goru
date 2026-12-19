// Her sayfaya üst bant ve alt bilgi ekler, sayfa numaralarını verir,
// içindekiler ile "soru → ölçüt → sayfa" haritasını sayfalardaki data-* bilgisinden kurar.
(function () {
  // Öğrenci numarası depoya girmez: yereldeki kisisel.js'ten okunur; "?depo" ile basılan kopyada gösterilmez.
  const no = document.getElementById("ogrenci-no");
  if (no && window.OGRENCI_NO && !location.search.includes("depo")) no.innerHTML = `Öğrenci no: ${window.OGRENCI_NO}<br>`;

  const OLCUTLER = [
    ["1", "1.1", "Problem tanımı ve başarı ölçütü"],
    ["1", "1.2", "Görüntü veri setinin kaynağı ve tanıtılması"],
    ["1", "1.3", "Görüntü elde etme koşulları ve veri kalitesi"],
    ["1", "1.4", "Görüntü ön işleme"],
    ["1", "1.5", "Veri bölme ve veri artırma"],
    ["2", "2.1", "Yöntem seçimi ve temel model"],
    ["2", "2.2", "Öznitelik çıkarımı veya model mimarisi"],
    ["2", "2.3", "Eğitim sürecinin anlatılması"],
    ["2", "2.4", "Aşırı öğrenme ile mücadele"],
    ["2", "2.5", "Model kaydı ve mobil entegrasyon hazırlığı"],
    ["3", "3.1", "Performans sonuçlarının sunumu"],
    ["3", "3.2", "Grafikler ve görselleştirme"],
    ["3", "3.3", "Görsel sonuçlar"],
    ["3", "3.4", "Hata analizi"],
    ["3", "3.5", "Açıklanabilirlik ve sınırlılıklar"],
    ["4", "4.1", "Mobil uygulama tasarımı (UI)"],
    ["4", "4.2", "Kullanılabilirlik ve kullanıcı deneyimi (UX)"],
    ["4", "4.3", "Modelin mobil tarafa entegrasyonu"],
    ["4", "4.4", "Teknik çalışırlık ve performans"],
    ["4", "4.5", "Sonuç, kaynakça ve akademik bütünlük"],
  ];

  const sayfalar = [...document.querySelectorAll(".sayfa")];
  const toplam = sayfalar.length;
  const iki = (n) => String(n).padStart(2, "0");

  sayfalar.forEach((s, i) => {
    const no = i + 1;
    s.dataset.no = no;
    if (s.classList.contains("kapak")) return;
    const ust = document.createElement("div");
    ust.className = "ust";
    ust.innerHTML = `<span><b>BİLM-437</b> · Bilgisayarlı Görü ve Görüntü Tanıma · Final projesi</span><span>${s.dataset.bolum || ""}</span>`;
    const alt = document.createElement("div");
    alt.className = "alt";
    alt.innerHTML = `<span>Giresun Üniversitesi · Bilgisayar Mühendisliği · İlhan Özgül</span><span>${iki(no)} / ${iki(toplam)}</span>`;
    s.prepend(ust);
    s.append(alt);
  });

  // Ölçüt → sayfa listesi
  const olcutSayfa = {};
  sayfalar.forEach((s) => {
    (s.dataset.olcut || "").split(",").map((x) => x.trim()).filter(Boolean).forEach((o) => {
      (olcutSayfa[o] = olcutSayfa[o] || []).push(Number(s.dataset.no));
    });
  });
  const aralik = (liste) => {
    if (!liste || !liste.length) return '<span class="bos">yazılacak</span>';
    const p = [];
    let bas = liste[0], son = liste[0];
    for (const n of liste.slice(1).concat([null])) {
      if (n === son + 1) { son = n; continue; }
      p.push(bas === son ? `${bas}` : `${bas}–${son}`);
      bas = son = n;
    }
    return p.join(", ");
  };

  const harita = document.getElementById("harita");
  if (harita) {
    let onceki = "";
    harita.innerHTML = "<tr><th>Soru</th><th>Ölçüt (5 puan)</th><th class='s'>Sayfa</th></tr>" +
      OLCUTLER.map(([soru, kod, ad]) => {
        const hucre = soru !== onceki ? `Soru ${soru}` : "";
        onceki = soru;
        return `<tr><td class="soru-hucre">${hucre}</td><td>${kod} ${ad}</td><td class="s">${aralik(olcutSayfa[kod])}</td></tr>`;
      }).join("");
  }

  const icindekiler = document.getElementById("icindekiler");
  if (icindekiler) {
    icindekiler.innerHTML = "<tr><th>Bölüm</th><th class='s'>Sayfa</th></tr>" +
      sayfalar.filter((s) => s.classList.contains("ayirac") || s.dataset.ana).map((s) =>
        `<tr${s.classList.contains("ayirac") ? ' class="vurgu"' : ""}><td>${s.dataset.icerik}</td><td class="s">${s.dataset.no}</td></tr>`
      ).join("");
  }

  // Kaynak numaraları (IEEE): metinde ilk geçiş sırasına göre verilir, kaynakça da bu sıraya dizilir.
  const kaynakca = document.getElementById("kaynakca");
  if (kaynakca) {
    const sira = [];
    document.querySelectorAll(".at").forEach((e) => {
      const nolar = e.dataset.k.split(" ").map((k) => {
        if (!sira.includes(k)) sira.push(k);
        return sira.indexOf(k) + 1;
      });
      e.textContent = nolar.sort((a, b) => a - b).map((n) => `[${n}]`).join(", ");
    });
    [...kaynakca.children]
      .sort((a, b) => sira.indexOf(a.dataset.k) - sira.indexOf(b.dataset.k))
      .forEach((li) => {
        li.prepend(`[${sira.indexOf(li.dataset.k) + 1}] `);
        kaynakca.append(li);
      });
  }
})();
