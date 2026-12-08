"""Pembentukan fitur dinamis dan profil sesuai Notebook 1 (15)."""
import re
import numpy as np
import pandas as pd

MAPEL = ['pai','matematika','pancasila','b.indonesia','pjok','senbud','b.inggris','b.madura','b.arab','ipas']
NAMA_MAPEL = dict(zip(MAPEL, ['Pendidikan Agama Islam','Matematika','Pendidikan Pancasila','Bahasa Indonesia','PJOK','Seni Budaya','Bahasa Inggris','Bahasa Madura','Bahasa Arab','IPAS']))
KATEGORI = {'Sains':['ipas'],'Numerasi':['matematika'],'Motorik':['pjok'],'Seni':['senbud'],'Literasi Bahasa':['b.indonesia','b.inggris','b.arab','b.madura'],'Sosial':['pai','pancasila']}
STAT = ['Last','Mean','Min','Max','Std','Trend']
PENANDA = ['ipas_belum_diajarkan','ipas_kosong_lain']
FITUR_SHORT = MAPEL + PENANDA
FITUR_LONG = [f'{m}_{s}' for m in MAPEL for s in STAT] + PENANDA
FITUR = FITUR_LONG
URUTAN_KATEGORI = ['Literasi Bahasa','Numerasi','Sains','Motorik','Seni','Sosial']
ALGORITMA = ['Decision Tree','Random Forest','XGBoost']
KOMBINASI = [(a,s) for a in ALGORITMA for s in ('short','long')]
VERSI_FITUR = 'long_dinamis_ddof1_v1'

def tingkat(kelas):
    m = re.search(r'\d+', str(kelas))
    if not m or not 1 <= int(m.group()) <= 6:
        raise ValueError('Tingkat kelas tidak valid.')
    return int(m.group())

def periode_info(p):
    tahun = (int(p)-1)//2
    return f'{tahun}/{tahun+1}', int(p)-2*tahun

def baca_rapor(file):
    # Konversi ID setelah normalisasi nama kolom; converter menjaga ID teks.
    df = pd.read_excel(file, sheet_name=0, dtype=str)
    df.columns = df.columns.str.strip().str.lower()
    wajib = ['id_siswa','kelas','semester','tahun_ajaran']+MAPEL
    if df.columns.duplicated().any():
        raise ValueError('Terdapat nama kolom ganda.')
    missing = set(wajib)-set(df.columns)
    if missing: raise ValueError('Kolom tidak ditemukan: '+', '.join(sorted(missing)))
    df['id_siswa'] = df.id_siswa.astype('string').str.strip()
    # Jangan simpan nama atau atribut identitas lain dalam data aplikasi.
    df = df[wajib].copy()
    tahun = pd.to_numeric(df.tahun_ajaran.astype('string').str.extract(r'^(\d{4})')[0],errors='coerce')
    sem = pd.to_numeric(df.semester,errors='coerce')
    if (df.id_siswa.isna()|df.id_siswa.eq('')|tahun.isna()|~sem.isin([1,2])).any():
        raise ValueError('Ada ID, tahun ajaran, atau semester tidak valid.')
    df['semester']=sem.astype(int)
    df['periode']=tahun.astype(int)*2+df.semester
    df['tingkat']=df.kelas.map(tingkat)
    for m in MAPEL:
        df[m]=pd.to_numeric(df[m],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if ((df[m]<0)|(df[m]>100)).any(): raise ValueError(f'Nilai {m} di luar rentang 0–100.')
    if df.loc[df.tingkat <= 2, 'ipas'].notna().any():
        raise ValueError('Periksa nilai IPAS pada kelas 1–2.')
    if df.duplicated(['id_siswa','periode']).any(): raise ValueError('Ada catatan ganda untuk ID dan periode yang sama.')
    # Gunakan kode id_siswa dari Excel, tanpa nama dan tanpa nomor samaran baru.
    if not df['id_siswa'].str.fullmatch(r'S\d{4}-\d{3,}').all():
        raise ValueError('Format ID siswa harus seperti S2020-001.')
    return df.sort_values(['id_siswa','periode']).reset_index(drop=True)

def opsi_target(riwayat, skenario='long'):
    """Target aktual atau semester berikutnya; syarat mengikuti skenario."""
    if skenario not in ('short', 'long'):
        raise ValueError('Skenario tidak dikenal.')
    rows={int(r.periode):r for _,r in riwayat.iterrows()}
    if not rows: return []
    akhir=max(rows)
    hasil=[]
    for t in sorted(p+1 for p in rows):
        if t-1 not in rows or (skenario == 'long' and t-2 not in rows): continue
        aktual=rows.get(t)
        # Jangan mengisi lubang historis dengan asumsi kenaikan kelas.
        if aktual is None and t != akhir+1: continue
        tahun, sem=periode_info(t)
        k=int(aktual.tingkat) if aktual is not None else int(rows[t-1].tingkat)+(sem==1)
        if not 1<=k<=6: continue
        hasil.append({'periode':t,'kelas':k,'semester':sem,'tahun':tahun,'historis':aktual is not None})
    return hasil

def indeks_target(raw):
    """Indeks target -> siswa -> target dan model yang memenuhi histori.
    SHORT menjadi syarat minimum; LONG hanya jika t-2 dan t-1 tersedia.
    Target aktual atau tepat satu semester setelah rapor terakhir.
    """
    hasil = {}
    for sid, hist in raw.groupby('id_siswa', sort=True):
        long_periods = {o['periode'] for o in opsi_target(hist, 'long')}
        for o in opsi_target(hist, 'short'):
            k = (o['kelas'], o['semester'], o['periode'])
            hasil.setdefault(k, {})[str(sid)] = {
                'target': o,
                'skenario': ('short', 'long') if o['periode'] in long_periods else ('short',)
            }
    return hasil


def validasi_acuan_aktual(bundle):
    """Tolak ekspor lama: notebook 15 menghasilkan 116 acuan mapel dan 68 kategori.
    Jumlah_Aktual merupakan kolom baru pada kedua tabel acuan.
    """
    keys = ['tingkat_kelas_target', 'semester_target']
    for nama, dim, domain, jumlah in [
        ('acuan_mapel', 'Mata Pelajaran', MAPEL, 116),
        ('acuan_kategori', 'Kategori', list(KATEGORI), 68)
    ]:
        t = bundle.get(nama)
        cols = keys + [dim, 'Nilai_Acuan', 'Jumlah_Aktual', 'Batas_Unggul']
        if not isinstance(t, pd.DataFrame) or not set(cols).issubset(t.columns):
            raise ValueError('Acuan lama terdeteksi. Gunakan model_6_skenario.joblib hasil ekspor Notebook 1 (15).')
        expected = {(k, s, m) for k in range(1, 7) for s in (1, 2) for m in domain
                    if not (k <= 2 and m in ('ipas', 'Sains'))}
        if len(t) != jumlah or set(t[keys+[dim]].itertuples(index=False, name=None)) != expected:
            raise ValueError('Kelompok nilai acuan tidak lengkap atau bukan hasil Notebook 1 (15).')
        v = t['Nilai_Acuan'].to_numpy(dtype=float)
        n = t['Jumlah_Aktual'].to_numpy(dtype=float)
        if not (np.isfinite(v).all() and ((v >= 0) & (v <= 100)).all() and
                np.isfinite(n).all() and (n > 0).all() and (n == np.floor(n)).all() and
                np.allclose(t['Batas_Unggul'].to_numpy(dtype=float), v + 5)):
            raise ValueError('Nilai acuan aktual tidak valid.')
        # Jumlah aktual dan nilai contoh dari output Cell 57, bukan acuan dibulatkan untuk prediksi.
        check_dim = 'matematika' if dim == 'Mata Pelajaran' else 'Numerasi'
        sample = t[(t.tingkat_kelas_target == 1) & (t.semester_target == 1) & (t[dim] == check_dim)].iloc[0]
        if int(sample.Jumlah_Aktual) != 211 or not np.isclose(float(sample.Nilai_Acuan), 87.74, atol=0.00501, rtol=0):
            raise ValueError('Acuan tidak cocok dengan keluaran Notebook 1 (15). Gunakan ekspor terbaru.')
    return True


def ambil_histori(riwayat, target, skenario='long'):
    """Seluruh rapor aktual sebelum target; SHORT hanya mensyaratkan t-1."""
    if skenario not in ('short', 'long'):
        raise ValueError('Skenario tidak dikenal.')
    t = int(target['periode'])
    h = riwayat.loc[riwayat.periode < t].sort_values('periode').copy()
    if h.periode.duplicated().any():
        raise ValueError('Catatan periode ganda.')
    wajib = {t-1} if skenario == 'short' else {t-2, t-1}
    if not wajib.issubset(set(h.periode)):
        raise ValueError('SHORT memerlukan semester t-1.' if skenario == 'short' else 'LONG memerlukan semester t-2 dan t-1.')
    if 'id_siswa' in h and h.id_siswa.nunique() != 1:
        raise ValueError('Riwayat harus berasal dari satu siswa.')
    return h


def fitur_prediksi(riwayat, target, skenario, median):
    h = ambil_histori(riwayat, target, skenario)
    satu = h.iloc[-1]
    if skenario == 'short':
        vals = {m: satu[m] for m in MAPEL}
        kolom = FITUR_SHORT
    elif skenario == 'long':
        vals = {}
        waktu = h.periode.to_numpy(dtype=float)
        for m in MAPEL:
            v = h[m].to_numpy(dtype=float)
            mask = ~np.isnan(v)
            valid, waktu_valid = v[mask], waktu[mask]
            vals.update({
                f'{m}_Last': float(valid[-1]) if len(valid) else np.nan,
                f'{m}_Mean': float(valid.mean()) if len(valid) else np.nan,
                f'{m}_Min': float(valid.min()) if len(valid) else np.nan,
                f'{m}_Max': float(valid.max()) if len(valid) else np.nan,
                f'{m}_Std': float(valid.std(ddof=1)) if len(valid) >= 2 else np.nan,
                f'{m}_Trend': float(np.polyfit(waktu_valid-waktu_valid[0], valid, 1)[0]) if len(valid) >= 2 else np.nan,
            })
        kolom = FITUR_LONG
    else:
        raise ValueError('Skenario tidak dikenal.')
    # Cell 28: penanda IPAS dari nilai semester terakhir, sebelum imputasi.
    kelas = tingkat(satu['kelas'])
    kosong = pd.isna(satu['ipas'])
    vals['ipas_belum_diajarkan'] = int(kosong and kelas in (1,2))
    vals['ipas_kosong_lain'] = int(kosong and kelas in (3,4,5,6))
    X = pd.DataFrame([vals], columns=kolom).fillna(pd.Series(median))
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError('Fitur belum lengkap setelah imputasi median training.')
    return X


def label(nilai,acuan):
    if pd.isna(nilai) or pd.isna(acuan): return 'Tidak tersedia'
    if nilai<acuan: return 'Perlu Pendampingan'
    if nilai<=acuan+5: return 'Baik'
    return 'Unggul'

def hitung_profil(nilai,kelas,sem,acuan):
    refs=acuan[(acuan.tingkat_kelas_target==kelas)&(acuan.semester_target==sem)].set_index('Kategori')['Nilai_Acuan']
    hasil=[]
    for kat,ms in KATEGORI.items():
        v=np.array([nilai[m] for m in ms],dtype=float)
        skor=float(v.mean()) if not np.isnan(v).any() else np.nan
        if kat=='Sains' and kelas<=2: skor=np.nan
        ref=refs.get(kat,np.nan)
        hasil.append({'Kategori':kat,'Nilai Prediksi':skor,'Nilai Acuan':ref,'Batas Unggul':ref+5,'Label':label(skor,ref)})
    return pd.DataFrame(hasil)

def prediksi(riwayat, target, bundle, algoritma, skenario):
    """Pilih sepuluh model mapel dari kombinasi yang dipilih, bukan model fallback."""
    if (algoritma, skenario) not in KOMBINASI:
        raise ValueError('Kombinasi model tidak dikenal.')
    X = fitur_prediksi(riwayat, target, skenario, bundle['median'][skenario])
    if list(X.columns) != list(bundle['fitur'][skenario]):
        raise ValueError('Urutan fitur berbeda dengan model ekspor.')
    models = bundle['models'][(algoritma, skenario)]
    # Notebook melatih XGBoost menggunakan ndarray float32.
    X_input = X.to_numpy(dtype=np.float32) if algoritma == 'XGBoost' else X
    hasil = {}
    for m in MAPEL:
        if m == 'ipas' and target['kelas'] <= 2:
            hasil[m] = np.nan
            continue
        hasil[m] = float(models[m].predict(X_input)[0])
        if not np.isfinite(hasil[m]):
            raise ValueError('Model menghasilkan nilai yang tidak valid.')
    return hasil, hitung_profil(hasil, target['kelas'], target['semester'], bundle['acuan_kategori'])


def acuan_mapel_target(bundle, kelas, semester, tabel=None):
    """Acuan asli notebook. Jangan mengestimasi rata-rata mapel dari kategori gabungan."""
    result = {m:np.nan for m in MAPEL}
    acuan = bundle['acuan_kategori']
    for kat, ms in KATEGORI.items():
        if len(ms)==1:
            x=acuan[(acuan.tingkat_kelas_target==kelas)&(acuan.semester_target==semester)&(acuan.Kategori==kat)]
            if not x.empty: result[ms[0]]=float(x.iloc[0].Nilai_Acuan)
    if tabel is None: tabel=bundle.get('acuan_mapel')
    if tabel is not None:
        cols=['tingkat_kelas_target','semester_target','Mata Pelajaran','Nilai_Acuan']
        if not set(cols)<=set(tabel.columns): raise ValueError('Format CSV acuan mapel tidak sesuai notebook.')
        x=tabel.copy()
        for c in cols[:2]+['Nilai_Acuan']: x[c]=pd.to_numeric(x[c],errors='raise')
        x=x[(x.tingkat_kelas_target==kelas)&(x.semester_target==semester)]
        if x['Mata Pelajaran'].duplicated().any(): raise ValueError('Acuan mapel ganda.')
        for _,r in x.iterrows():
            if r['Mata Pelajaran'] in result: result[r['Mata Pelajaran']]=float(r.Nilai_Acuan)
    if kelas<=2: result['ipas']=np.nan
    return result


def rincian_mapel(nilai, refs, kelas):
    return pd.DataFrame([{'Kategori':kat,'Mata Pelajaran':NAMA_MAPEL[m],
        'Nilai Prediksi':nilai[m], 'Nilai Acuan Mapel':refs[m],
        'Label Mapel':label(nilai[m],refs[m])}
        for kat,ms in KATEGORI.items() for m in ms])


def laporan_pdf(kode_siswa, target, profil, detail, sumber, algoritma, skenario, jumlah_histori):
    """Laporan nilai prediksi (bukan nilai rapor resmi)."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, KeepTogether
    if not re.fullmatch(r'S\d{4}-\d{3,}', str(kode_siswa)):
        raise ValueError('Format ID siswa harus seperti S2020-001.')
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=30,leftMargin=30,topMargin=28,bottomMargin=28)
    styles=getSampleStyleSheet()
    normal=ParagraphStyle('small',parent=styles['Normal'],fontSize=8.5,leading=11)
    heading=ParagraphStyle('head',parent=styles['Title'],fontSize=16,leading=20,alignment=TA_CENTER,textColor=colors.HexColor('#183A72'))
    def txt(v): return '-' if pd.isna(v) else f'{v:.2f}'
    def table(rows,widths,header=None):
        t=Table(rows,colWidths=widths,hAlign='LEFT')
        commands=[('FONTNAME',(0,0),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8.5),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('GRID',(0,0),(-1,-1),.8,colors.HexColor('#64748B')),('ALIGN',(1,0),(-1,-1),'CENTER'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
        if header: commands += [('BACKGROUND',(0,0),(-1,0),colors.HexColor(header)),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold')]
        t.setStyle(TableStyle(commands)); return t
    story=[Paragraph('LAPORAN PREDIKSI PROFIL CAPAIAN AKADEMIK',heading),Paragraph(escape(f'SDIT Ulil Albab | {algoritma} - {skenario.title()} History'),normal),Spacer(1,8)]
    story.append(table([['Kode siswa',Paragraph(escape(kode_siswa),normal)],['Kelas / semester',f"{target['kelas']} / {target['semester']}"],['Tahun ajaran',target['tahun']],['Sumber masukan',Paragraph(escape(sumber),normal)],['Jumlah histori',str(jumlah_histori)+' semester'],['Sumber acuan',Paragraph('Seluruh rapor aktual penelitian (lintas tahun ajaran)',normal)]],[125,410]))
    story.append(Spacer(1,9))
    palette={'Unggul':'#D6EBC8','Baik':'#F6EAC1','Perlu Pendampingan':'#F9D8CB','Tidak tersedia':'#E8EDF2'}
    for no, kat in enumerate(URUTAN_KATEGORI, 1):
        r=profil.loc[profil.Kategori==kat].iloc[0]
        header=table([[f'{no}. {kat}',r.Label,'Nilai: '+txt(r['Nilai Prediksi']),'Acuan: '+txt(r['Nilai Acuan'])]],[125,155,125,130],palette[r.Label])
        ada_aktual = 'Nilai Aktual' in detail.columns
        rows=[['Mata pelajaran'] + (['Nilai aktual'] if ada_aktual else []) + ['Nilai prediksi','Acuan mapel']]
        for _,d in detail[detail.Kategori==kat].iterrows():
            rows.append([d['Mata Pelajaran']] + ([txt(d['Nilai Aktual'])] if ada_aktual else []) + [txt(d['Nilai Prediksi']),txt(d['Nilai Acuan Mapel'])])
        widths = [235,100,100,100] if ada_aktual else [255,140,140]
        story.append(KeepTogether([header,table(rows,widths,'#E8EEF5'),Spacer(1,5)]))
    story += [Paragraph('<b>Aturan label:</b> Perlu Pendampingan: nilai di bawah acuan; Baik: acuan sampai acuan + 5 (inklusif); Unggul: di atas acuan + 5.',normal),Spacer(1,3),Paragraph('Acuan berasal dari seluruh nilai rapor aktual penelitian menurut tingkat kelas dan semester, digabung lintas tahun ajaran (bukan berdasarkan pembagian dataset). Tanda (-) berarti tidak tersedia. Hasil prediksi hanya informasi pendukung guru, bukan nilai rapor resmi.',normal)]
    doc.build(story)
    return buf.getvalue()
