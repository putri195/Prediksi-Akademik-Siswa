"""Pembentukan fitur dan profil identik dengan notebook penelitian."""
import re
import numpy as np
import pandas as pd

MAPEL = ['pai','matematika','pancasila','b.indonesia','pjok','senbud','b.inggris','b.madura','b.arab','ipas']
NAMA_MAPEL = dict(zip(MAPEL, ['Pendidikan Agama Islam','Matematika','Pendidikan Pancasila','Bahasa Indonesia','PJOK','Seni Budaya','Bahasa Inggris','Bahasa Madura','Bahasa Arab','IPAS']))
KATEGORI = {'Sains':['ipas'],'Numerasi':['matematika'],'Motorik':['pjok'],'Seni':['senbud'],'Literasi Bahasa':['b.indonesia','b.inggris','b.arab','b.madura'],'Sosial':['pai','pancasila']}
STAT = ['Last','Mean','Min','Max','Std','Trend']
FITUR = [f'{m}_{s}' for m in MAPEL for s in STAT]+['ipas_belum_diajarkan','ipas_kosong_lain']

def tingkat(kelas):
    m = re.search(r'\d+', str(kelas))
    if not m or not 1 <= int(m.group()) <= 6:
        raise ValueError(f'Tingkat kelas tidak valid: {kelas}')
    return int(m.group())

def periode_info(p):
    tahun = (int(p)-1)//2
    return f'{tahun}/{tahun+1}', int(p)-2*tahun

def baca_rapor(file):
    # Konversi ID setelah normalisasi nama kolom; converter menjaga ID teks.
    df = pd.read_excel(file, sheet_name=0, dtype=str)
    df.columns = df.columns.str.strip().str.lower()
    wajib = ['id_siswa','nama_siswa','kelas','semester','tahun_ajaran']+MAPEL
    if df.columns.duplicated().any():
        raise ValueError('Terdapat nama kolom ganda.')
    missing = set(wajib)-set(df.columns)
    if missing: raise ValueError('Kolom tidak ditemukan: '+', '.join(sorted(missing)))
    df['id_siswa'] = df.id_siswa.astype('string').str.strip()
    df['nama_siswa'] = df.nama_siswa.astype('string').str.strip()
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
    if df.duplicated(['id_siswa','periode']).any(): raise ValueError('Ada catatan ganda untuk ID dan periode yang sama.')
    return df.sort_values(['id_siswa','periode']).reset_index(drop=True)

def opsi_target(riwayat):
    """Target historis + semester berikutnya; tidak ada prediksi rekursif."""
    rows={int(r.periode):r for _,r in riwayat.iterrows()}
    if not rows: return []
    akhir=max(rows)
    hasil=[]
    for t in sorted(p+1 for p in rows):
        if t-2 not in rows or t-1 not in rows: continue
        aktual=rows.get(t)
        # Jangan mengisi lubang historis dengan asumsi kenaikan kelas.
        if aktual is None and t != akhir+1: continue
        tahun, sem=periode_info(t)
        k=int(aktual.tingkat) if aktual is not None else int(rows[t-1].tingkat)+(sem==1)
        if not 1<=k<=6: continue
        hasil.append({'periode':t,'kelas':k,'semester':sem,'tahun':tahun,'historis':aktual is not None})
    return hasil

def fitur_long(dua,satu,median,kolom=FITUR):
    vals={}
    for m in MAPEL:
        v=np.array([dua[m],satu[m]],dtype=float)
        valid=v[~np.isnan(v)]
        vals.update({f'{m}_Last':valid[-1] if len(valid) else np.nan,
                     f'{m}_Mean':valid.mean() if len(valid) else np.nan,
                     f'{m}_Min':valid.min() if len(valid) else np.nan,
                     f'{m}_Max':valid.max() if len(valid) else np.nan,
                     f'{m}_Std':valid.std(ddof=1) if len(valid)>=2 else np.nan,
                     f'{m}_Trend':v[1]-v[0] if len(valid)==2 else np.nan})
    kelas=tingkat(satu['kelas'])
    kosong=pd.isna(satu['ipas'])
    vals['ipas_belum_diajarkan']=int(kosong and kelas in (1,2))
    vals['ipas_kosong_lain']=int(kosong and kelas in (3,4,5,6))
    X=pd.DataFrame([vals]).reindex(columns=kolom).fillna(pd.Series(median))
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all(): raise ValueError('Fitur belum lengkap setelah imputasi median training.')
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

def prediksi(riwayat,target,bundle):
    t=target['periode']
    rows=riwayat.set_index('periode')
    X=fitur_long(rows.loc[t-2],rows.loc[t-1],bundle['median_long'],bundle['fitur'])
    hasil={m:float(bundle['models'][m].predict(X)[0]) for m in MAPEL if not (m=='ipas' and target['kelas']<=2)}
    if target['kelas']<=2: hasil['ipas']=np.nan
    return hasil,hitung_profil(hasil,target['kelas'],target['semester'],bundle['acuan_kategori'])


def target_manual(kelas, semester, tahun_awal):
    """Membentuk target dan dua semester pendahulu (asumsi naik kelas normal)."""
    kelas, semester, tahun_awal = int(kelas), int(semester), int(tahun_awal)
    if not 2 <= kelas <= 6 or semester not in (1, 2):
        raise ValueError('Long History memerlukan dua semester sebelumnya; target kelas 2–6.')
    t = tahun_awal * 2 + semester
    target = dict(periode=t, kelas=kelas, semester=semester,
                  tahun=f'{tahun_awal}/{tahun_awal+1}', historis=False)
    rows = []
    for offset in (2, 1):
        p = t-offset
        tahun, sem = periode_info(p)
        k = kelas - (int(tahun.split('/')[0]) != tahun_awal)
        rows.append(dict(periode=p, kelas=str(k), tingkat=k, semester=sem,
                         tahun_ajaran=tahun, **{m:np.nan for m in MAPEL}))
    return target, pd.DataFrame(rows)


def riwayat_edit(prior, edited, manual=False):
    """Salin nilai editor tanpa mengubah dataset; pertahankan metadata semester."""
    out = prior.sort_values('periode').copy().reset_index(drop=True)
    if len(out)!=2 or int(out.periode.iloc[1])-int(out.periode.iloc[0])!=1:
        raise ValueError('Diperlukan tepat dua semester berurutan.')
    for i, r in out.iterrows():
        for m in MAPEL:
            v = edited.loc[m, f'Semester {i+1}']
            if m=='ipas' and tingkat(r.kelas)<=2:
                out.at[i,m]=np.nan
                continue
            if pd.isna(v):
                if manual and m!='ipas':
                    raise ValueError(f'Isi {NAMA_MAPEL[m]} pada riwayat semester {i+1}.')
                out.at[i,m]=np.nan
                continue
            v=float(v)
            if not np.isfinite(v) or not 0<=v<=100:
                raise ValueError(f'Nilai {NAMA_MAPEL[m]} harus 0–100.')
            out.at[i,m]=v
    return out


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


def laporan_pdf(nama, target, profil, detail, sumber):
    """Laporan satu halaman, nilai prediksi (bukan nilai rapor resmi)."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, KeepTogether
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=30,leftMargin=30,topMargin=28,bottomMargin=28)
    styles=getSampleStyleSheet()
    normal=ParagraphStyle('small',parent=styles['Normal'],fontSize=8.5,leading=11)
    heading=ParagraphStyle('head',parent=styles['Title'],fontSize=16,leading=20,alignment=TA_CENTER,textColor=colors.HexColor('#183A72'))
    def txt(v): return '-' if pd.isna(v) else f'{v:.2f}'
    def table(rows,widths,header=None):
        t=Table(rows,colWidths=widths,hAlign='LEFT')
        commands=[('FONTNAME',(0,0),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8.5),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#B6C4D4')),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
        if header: commands += [('BACKGROUND',(0,0),(-1,0),colors.HexColor(header)),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold')]
        t.setStyle(TableStyle(commands)); return t
    story=[Paragraph('LAPORAN PREDIKSI PROFIL CAPAIAN AKADEMIK',heading),Paragraph('SDIT Ulil Albab | Random Forest - Long History',normal),Spacer(1,8)]
    story.append(table([['Nama siswa',Paragraph(escape(str(nama)),normal)],['Kelas / semester',f"{target['kelas']} / {target['semester']}"],['Tahun ajaran',target['tahun']],['Sumber masukan',Paragraph(escape(sumber),normal)]],[125,410]))
    story.append(Spacer(1,9))
    palette={'Unggul':'#D6EBC8','Baik':'#F6EAC1','Perlu Pendampingan':'#F9D8CB','Tidak tersedia':'#E8EDF2'}
    for kat in ['Literasi Bahasa','Numerasi','Sains','Motorik','Seni','Sosial']:
        r=profil.loc[profil.Kategori==kat].iloc[0]
        header=table([[kat,r.Label,'Nilai: '+txt(r['Nilai Prediksi']),'Acuan: '+txt(r['Nilai Acuan'])]],[125,155,125,130],palette[r.Label])
        rows=[['Mata pelajaran','Nilai prediksi','Acuan mapel']]
        for _,d in detail[detail.Kategori==kat].iterrows():
            rows.append([d['Mata Pelajaran'],txt(d['Nilai Prediksi']),txt(d['Nilai Acuan Mapel'])])
        story.append(KeepTogether([header,table(rows,[255,140,140],'#E8EEF5'),Spacer(1,5)]))
    story += [Paragraph('<b>Aturan label:</b> Perlu Pendampingan: nilai di bawah acuan; Baik: acuan sampai acuan + 5 (inklusif); Unggul: di atas acuan + 5.',normal),Spacer(1,3),Paragraph('Acuan berasal dari data training menurut kelas dan semester target. Tanda (-) berarti tidak tersedia. Hasil prediksi hanya informasi pendukung guru, bukan nilai rapor resmi.',normal)]
    doc.build(story)
    return buf.getvalue()
