from pathlib import Path
from io import BytesIO
import hashlib
import joblib
import sklearn
import xgboost
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from engine import (MAPEL, NAMA_MAPEL, KATEGORI, URUTAN_KATEGORI,
                    ALGORITMA, KOMBINASI, VERSI_FITUR, FITUR_SHORT, FITUR_LONG,
                    baca_rapor, indeks_target, periode_info, validasi_acuan_aktual, ambil_histori, prediksi,
                    acuan_mapel_target, rincian_mapel, laporan_pdf, hitung_profil)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'model_6_skenario.joblib'
st.set_page_config(page_title='Profil Capaian Akademik | SDIT Ulil Albab',page_icon='📘',layout='wide')
st.markdown('''<style>
.block-container{max-width:1150px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(110deg,#183A72,#2864BA);color:white;border-radius:18px;padding:28px 32px;margin-bottom:22px}
.hero h1{color:white;font-size:2rem;margin:0 0 8px;padding:0}.hero p{color:#E6EEFF;margin:0;line-height:1.5}

/* Tabel statis agar perataan dan garis konsisten, termasuk pada tema gelap. */
.rapor-table-wrap{width:100%;overflow-x:auto;margin:0.5rem 0 1rem}
.rapor-table-wrap table.rapor-table{width:100%;border-collapse:collapse!important;border:2px solid #475569!important;background:#ffffff!important;color:#172b46!important;font-size:0.95rem;line-height:1.45;margin:0!important}
.rapor-table-wrap table.rapor-table th,.rapor-table-wrap table.rapor-table td{border:1.5px solid #64748b!important;padding:10px 12px!important;vertical-align:middle!important;text-align:center!important;color:#172b46!important}
.rapor-table-wrap table.rapor-table thead th{background:#dce8f7!important;color:#183a72!important;font-weight:700!important;border-bottom:2px solid #475569!important}
.rapor-table-wrap table.rapor-table tbody tr:nth-child(odd) td{background:#ffffff!important}
.rapor-table-wrap table.rapor-table tbody tr:nth-child(even) td{background:#f1f5fa!important}
.rapor-table-wrap table.rapor-table tbody td{font-weight:500!important;font-variant-numeric:tabular-nums}
.rapor-table-wrap table.rapor-table th:first-child,.rapor-table-wrap table.rapor-table td:first-child{text-align:left!important}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def muat_model(path, mtime):
    b = joblib.load(path)  # hanya file lokal tepercaya dari notebook sendiri
    if b.get('schema') != 2 or b.get('versi_fitur') != VERSI_FITUR:
        raise ValueError('Gunakan ekspor enam skenario dari notebook Long History terbaru.')
    if b.get('sklearn_version') != sklearn.__version__ or b.get('xgboost_version') != xgboost.__version__:
        raise ValueError(f"Samakan versi pustaka: scikit-learn {b.get('sklearn_version')}, XGBoost {b.get('xgboost_version')}.")
    if set(b['models']) != set(KOMBINASI):
        raise ValueError('Enam kombinasi model belum lengkap.')
    for skenario, fitur in [('short', FITUR_SHORT), ('long', FITUR_LONG)]:
        if list(b['fitur'][skenario]) != fitur:
            raise ValueError('Urutan fitur tidak sesuai notebook.')
        med = pd.Series(b['median'][skenario]).reindex(fitur[:-2])
        if not np.isfinite(med.to_numpy(dtype=float)).all():
            raise ValueError('Median data pelatihan tidak lengkap.')
    for (alg, skenario), models in b['models'].items():
        fitur = b['fitur'][skenario]
        if set(models) != set(MAPEL):
            raise ValueError('Model per mata pelajaran tidak lengkap.')
        for model in models.values():
            if model.n_features_in_ != len(fitur):
                raise ValueError('Jumlah fitur model tidak sesuai.')
            if alg != 'XGBoost' and list(model.feature_names_in_) != fitur:
                raise ValueError('Nama fitur model tidak sesuai.')
    validasi_acuan_aktual(b)
    return b


def nama_model(kombinasi):
    return f'{kombinasi[0]} – {kombinasi[1].upper()}'


def format_nilai(v):
    return f'{v:.2f}' if pd.notna(v) else '—'


def tabel_nilai(df):
    """Tabel baca-saja dengan nilai rata tengah dan garis pembatas yang jelas."""
    # Salin data agar format tampilan tidak mengubah nilai asli atau unduhan CSV.
    tampil = df.copy()
    for c in tampil.columns:
        if pd.api.types.is_integer_dtype(tampil[c]):
            tampil[c] = tampil[c].map(lambda v: str(v) if pd.notna(v) else '—')
        elif pd.api.types.is_numeric_dtype(tampil[c]):
            tampil[c] = tampil[c].map(format_nilai)
        else:
            tampil[c] = tampil[c].fillna('—')
    html = tampil.to_html(index=False, escape=True, border=0,
                           classes='rapor-table', justify='center')
    st.markdown('<div class="rapor-table-wrap">' + html + '</div>',
                unsafe_allow_html=True)


with st.sidebar:
    st.markdown('## 📘 Akademik SDIT')
    st.caption('Sistem pendukung pemantauan akademik')
    menu = st.radio('Navigasi', ['Beranda', 'Prediksi Akademik'], label_visibility='collapsed')
    st.divider()
    st.markdown('**6 kombinasi model prediksi**')
    st.caption('Model pilihan penelitian: Random Forest LONG')
    st.caption('Penelitian Putri Qurratu Aini · Universitas Trunojoyo Madura')
    st.caption('Penggunaan terbatas untuk pihak sekolah yang berwenang.')

if menu == 'Beranda':
    st.markdown('<div class="hero"><h1>Sistem Prediksi Profil Capaian Akademik Siswa</h1><p>SDIT Ulil Albab • Prediksi nilai rapor semester berikutnya menggunakan riwayat akademik aktual.</p></div>', unsafe_allow_html=True)
    st.subheader('Model terbaik penelitian: Random Forest LONG')
    st.write('Random Forest LONG dipilih berdasarkan rata-rata MAE validation terendah (2,9047) dari enam kombinasi algoritma dan skenario riwayat. Data penelitian mencakup tahun ajaran 2020/2021–2025/2026. Short History menggunakan satu semester terakhir; Long History menggunakan seluruh riwayat aktual sebelum target (2–11 semester pada data penelitian).')
    for c, (judul, nilai) in zip(st.columns(3), [('Siswa unik','273'),('Pasangan prediksi','1.522'),('Kombinasi eksperimen','6')]):
        c.metric(judul, nilai)
    st.caption('Hasil evaluasi tersimpan pada Notebook 1 (15), bukan evaluasi ulang dataset yang diunggah. Pada aplikasi, SHORT juga dapat digunakan apabila hanya ada satu semester pendahulu; target tambahan ini di luar sampel perbandingan berpasangan notebook.')
    for c, (judul, nilai) in zip(st.columns(4), [('MAE Testing','2,8983'),('RMSE Testing','3,8314'),('R² Testing','0,6317'),('Kesesuaian profil','76,24%')]):
        c.metric(judul, nilai)
    st.caption('Random Forest LONG: 616 dari 808 pasangan label kategori sesuai. Kesesuaian label mata pelajaran: 73,47% (1.011 dari 1.376 pasangan valid). Hasil kesesuaian tersebut bukan hasil semua model.')
    data = pd.DataFrame([
        ('Random Forest – LONG',2.9047,2.8983), ('XGBoost – LONG',3.0192,3.0072),
        ('Random Forest – SHORT',3.0721,3.0610), ('XGBoost – SHORT',3.1243,3.0932),
        ('Decision Tree – SHORT',3.4010,3.4439), ('Decision Tree – LONG',3.4850,3.4586)
    ], columns=['Model','Validation','Testing'])
    st.subheader('Perbandingan kinerja model')
    fig = px.bar(data.melt(id_vars='Model',var_name='Data',value_name='MAE'),x='MAE',y='Model',color='Data',barmode='group',orientation='h',color_discrete_sequence=['#1D4E92','#8BAEE3'],text_auto='.4f')
    fig.update_layout(height=390,yaxis={'categoryorder':'array','categoryarray':data.Model.tolist()[::-1]},legend_title_text='',margin=dict(l=10,r=15,t=10,b=10),xaxis_range=[0,4])
    st.plotly_chart(fig,use_container_width=True)
    st.subheader('Kesesuaian label per kategori')
    tabel_nilai(pd.DataFrame([
        ('Literasi Bahasa',142,121,'85,21%'), ('Numerasi',142,111,'78,17%'),
        ('Sains',98,64,'65,31%'), ('Motorik',142,96,'67,61%'),
        ('Seni',142,112,'78,87%'), ('Sosial',142,112,'78,87%')
    ], columns=['Kategori','Jumlah Valid','Jumlah Sesuai','Kesesuaian']))
    st.caption('Acuan empiris berasal dari 2.199 catatan rapor aktual milik 337 siswa, digabung lintas tahun ajaran menurut tingkat kelas dan semester. Acuan mencakup data aktual pengujian, sehingga kesesuaian label bukan evaluasi dengan acuan independen. Evaluasi regresi tetap menggunakan pembagian data penelitian.')
    st.subheader('Cara kerja sistem')
    for c,(n,j,d) in zip(st.columns(4),[
        ('01','Riwayat akademik','Satu semester terakhir (SHORT) atau seluruh histori sebelum target (LONG).'),
        ('02','Pembentukan fitur','10 atau 60 fitur dasar, ditambah dua indikator IPAS. Median berasal dari data pelatihan.'),
        ('03','Prediksi nilai','Pilih satu dari enam kombinasi; setiap kombinasi memiliki 10 model regresi.'),
        ('04','Profil capaian','Enam kategori dengan label berdasarkan seluruh rapor aktual, dikelompokkan menurut kelas dan semester.')]):
        with c:
            st.markdown(f'**{n} · {j}**'); st.write(d)
    st.subheader('Kategori capaian akademik')
    tabel_nilai(pd.DataFrame([{'Kategori':k,'Mata pelajaran penyusun':', '.join(NAMA_MAPEL[m] for m in KATEGORI[k])} for k in URUTAN_KATEGORI]))
    st.info('Prediksi merupakan gambaran awal, bukan nilai rapor resmi atau dasar tunggal keputusan akademik. IPAS belum diajarkan pada kelas 1–2.')
    st.stop()

st.markdown('<div class="hero"><h1>Prediksi Akademik</h1><p>Pilih tahun ajaran target terlebih dahulu, kemudian kelas, semester, model prediksi, dan ID siswa yang memenuhi syarat. Seluruh nilai bersumber dari rapor aktual dan tidak dapat diubah.</p></div>', unsafe_allow_html=True)
local = BASE / 'data skripsi (2).xlsx'
with st.expander('Sumber data rapor', expanded=not local.exists()):
    upload = st.file_uploader('Unggah Excel rapor (format penelitian)', type=['xlsx'])
    st.caption('Dataset lokal digunakan otomatis jika tidak ada unggahan. Nama siswa tidak ditampilkan. Acuan tetap menggunakan seluruh rapor aktual penelitian yang tersimpan dalam ekspor Notebook 1 (15).')
if upload is None and not local.exists():
    st.info('Letakkan Excel rapor di folder aplikasi atau unggah melalui menu di atas.'); st.stop()
try:
    data_bytes = upload.getvalue() if upload is not None else local.read_bytes()
    digest = hashlib.sha256(data_bytes).hexdigest()
    if st.session_state.get('data_digest_id_siswa') != digest or 'rapor_id_siswa' not in st.session_state:
        st.session_state['rapor_id_siswa'] = baca_rapor(BytesIO(data_bytes))
        st.session_state['indeks_target_v3'] = indeks_target(st.session_state['rapor_id_siswa'])
        st.session_state['data_digest_id_siswa'] = digest
        st.session_state.pop('rapor_anonim', None)
        st.session_state.pop('data_digest', None)
        st.session_state.pop('hasil',None)
    raw = st.session_state['rapor_id_siswa']
except Exception:
    st.error('Data tidak dapat dibaca. Periksa kolom wajib, format ID (contoh S2020-001), kelas, semester, tahun ajaran, nilai 0–100, IPAS kelas awal, dan catatan ganda.'); st.stop()
if raw.empty:
    st.warning('Dataset kosong.'); st.stop()

st.subheader('1. Pilih periode target prediksi')
# Semua pilihan target dihimpun dari siswa yang memiliki minimal t-1.
# Model dipilih setelah tiga atribut target, lalu ID difilter sesuai skenario.
if 'indeks_target_v3' not in st.session_state:
    st.session_state['indeks_target_v3'] = indeks_target(raw)
idx = st.session_state['indeks_target_v3']
if not idx:
    st.warning('Tidak ada siswa dengan riwayat semester tepat sebelum target.'); st.stop()
# Tahun ajaran dipilih terlebih dahulu. Gunakan tahun awal periode akademik,
# bukan tahun angkatan dalam ID siswa.
tahun_opsi = sorted({(int(k[2])-1)//2 for k in idx})
tahun_awal = st.selectbox('Tahun ajaran target', tahun_opsi, index=None,
    placeholder='Pilih tahun ajaran', format_func=lambda y: f'{y}/{y+1}',
    key=f'tahun_target_v5_{digest}')
if tahun_awal is None:
    st.caption('Pilih tahun ajaran target terlebih dahulu.'); st.stop()

# Kelas baru ditampilkan setelah tahun ajaran dipilih.
kelas_opsi = sorted({k[0] for k in idx if (int(k[2])-1)//2 == tahun_awal})
kelas = st.selectbox('Kelas target', kelas_opsi, index=None,
    placeholder='Pilih kelas', format_func=lambda v: f'Kelas {v}',
    key=f'kelas_target_v5_{digest}_{tahun_awal}')
if kelas is None:
    st.caption('Pilih kelas target.'); st.stop()

# Semester baru ditampilkan setelah kelas dipilih.
sem_opsi = sorted({k[1] for k in idx if k[0] == kelas and (int(k[2])-1)//2 == tahun_awal})
sem = st.selectbox('Semester target', sem_opsi, index=None,
    placeholder='Pilih semester', format_func=lambda v: f'Semester {v}',
    key=f'sem_target_v5_{digest}_{tahun_awal}_{kelas}')
if sem is None:
    st.caption('Pilih semester target.'); st.stop()
t = int(tahun_awal)*2 + int(sem)
calon = idx[(kelas,sem,t)]
# Filter berdasarkan riwayat aktual seluruh siswa dalam dataset, bukan split eksperimen.
calon_short = {sid: d for sid, d in calon.items() if 'short' in d['skenario']}
calon_long = {sid: d for sid, d in calon.items() if 'long' in d['skenario']}
st.caption(f'{len(calon_short)} siswa memenuhi syarat SHORT; {len(calon_long)} siswa memenuhi syarat LONG.')

st.subheader('2. Pilih model prediksi')
# Enam kombinasi ditampilkan apabila kedua skenario mempunyai siswa yang memenuhi syarat.
# Jika tidak ada siswa dengan t−2 dan t−1, hanya tiga model SHORT yang tersedia.
kandidat_skenario = {'short': calon_short, 'long': calon_long}
kombinasi = [k for k in KOMBINASI if kandidat_skenario[k[1]]]
pilihan_model = st.selectbox('Model prediksi', kombinasi,
    index=None, placeholder='Pilih model prediksi', format_func=nama_model,
    key=f'model_target_v5_{digest}_{kelas}_{sem}_{t}')
st.caption('SHORT memerlukan catatan semester t−1. LONG memerlukan catatan t−2 dan t−1, kemudian menggunakan seluruh histori aktual sebelum target.')
if not calon_long:
    st.info('Tidak ada siswa dengan dua semester pendahulu berurutan pada target ini. Tiga model SHORT tetap tersedia.')
if pilihan_model is None:
    st.stop()
algoritma, skenario = pilihan_model
calon_terfilter = kandidat_skenario[skenario]

st.subheader('3. Pilih siswa')
# Key mencakup target dan model, sehingga pilihan ID lama tidak terbawa saat filter berubah.
sid = st.selectbox('ID siswa', sorted(calon_terfilter), index=None, placeholder='Pilih ID siswa',
    key=f'id_target_v5_{digest}_{kelas}_{sem}_{t}_{algoritma}_{skenario}')
st.caption(f'{len(calon_terfilter)} siswa memenuhi persyaratan model {nama_model(pilihan_model)}. Daftar berasal dari seluruh ID pada Excel, termasuk angkatan lama. Nama siswa tidak ditampilkan.')
if skenario == 'short':
    st.caption('Siswa dengan hanya satu semester pendahulu tetap dapat dipilih. Siswa dengan histori lebih panjang juga dapat menggunakan SHORT.')
if sid is None:
    st.stop()
hist = raw.loc[raw.id_siswa == sid].sort_values('periode').copy()
target = calon_terfilter[sid]['target']
prefix = f'{digest}_{sid}_{skenario}'
history = ambil_histori(hist, target, skenario)
prior = history.tail(1) if skenario == 'short' else history
jumlah_histori = len(prior)
a,b = st.columns(2)
a.metric('Jumlah histori yang tersedia', len(history))
b.metric('Jumlah histori yang digunakan', jumlah_histori)
st.caption(f'{skenario.upper()} menggunakan {jumlah_histori} semester sebelum target, dengan {12 if skenario == "short" else 62} fitur akhir. Nilai target maupun semester setelahnya tidak menjadi masukan.')
with st.expander('Periode yang digunakan sebagai masukan', expanded=False):
    for r in prior.itertuples(index=False):
        st.write(f'Kelas {r.kelas} · Semester {r.semester} · {r.tahun_ajaran}')
    st.divider()
    st.markdown('**Lihat nilai aktual historis**')
    st.caption('Pilih satu periode sebelum target. Nilai tidak dapat diedit. Periode yang bukan masukan model ditandai.')
    periode_input = set(prior.periode)
    periode_labels = {int(r.periode): f'Kelas {r.kelas} · Semester {r.semester} · {r.tahun_ajaran}' +
                       (' — Masukan model' if r.periode in periode_input else ' — Bukan masukan SHORT')
                       for r in history.itertuples(index=False)}
    lihat = st.selectbox('Kelas dan semester historis', list(periode_labels), index=None,
        placeholder='Pilih kelas dan semester untuk membuka nilai', format_func=periode_labels.get,
        key=f'lihat_historis_{prefix}_{t}')
    if lihat is not None:
        r = history.loc[history.periode == lihat].iloc[0]
        st.markdown(f'**Nilai aktual — {periode_labels[lihat]}**')
        tabel_nilai(pd.DataFrame({'Mata Pelajaran':[NAMA_MAPEL[m] for m in MAPEL], 'Nilai Aktual':[r[m] for m in MAPEL]}))
        if r.tingkat <= 2:
            st.caption('IPAS belum diajarkan; nilai kosong bukan nol.')
if target['historis']:
    st.info('Prediksi retrospektif. Nilai aktual target hanya ditampilkan sebagai pembanding setelah prediksi, bukan sebagai fitur. Hasil per siswa ini bukan evaluasi test set independen.')
else:
    st.info('Prediksi semester berikutnya menggunakan rapor aktual yang tersedia, dengan asumsi kenaikan kelas normal. Tidak menggunakan prediksi semester sebelumnya.')
if skenario == 'short' and not {t-2, t-1}.issubset(set(history.periode)):
    st.caption('Target ini dapat diprediksi dengan SHORT, tetapi tidak memenuhi syarat pasangan SHORT–LONG pada evaluasi notebook. Model tidak dilatih ulang.')
if not MODEL_PATH.is_file():
    st.warning('Model belum tersedia. Salin model_6_skenario.joblib yang sudah berhasil diekspor oleh Notebook 1 (15) ke folder aplikasi. Jangan gunakan file ekspor lama.'); st.stop()
try:
    mtime = MODEL_PATH.stat().st_mtime_ns
    bundle = muat_model(str(MODEL_PATH), mtime)
except ValueError as e:
    st.error(str(e)); st.stop()
except Exception:
    import logging
    logging.exception("Gagal memuat model")
    st.error("Model tidak dapat dimuat. Periksa Logs pada Manage app.")
    st.stop()
key = ('acuan_aktual_target_v4', digest, sid, t, algoritma, skenario, mtime)
if st.button('Prediksi nilai akademik', type='primary', use_container_width=True):
    try:
        with st.spinner('Menghitung nilai dan profil capaian akademik...'):
            nilai, profil = prediksi(hist,target,bundle,algoritma,skenario)
        st.session_state['hasil'] = (key,nilai,profil)
    except Exception:
        st.session_state.pop('hasil',None)
        st.error('Prediksi gagal. Periksa kesesuaian model dan fitur dari notebook.')
result = st.session_state.get('hasil')
if result is None or result[0] != key:
    st.caption('Klik Prediksi nilai akademik untuk kombinasi yang dipilih.'); st.stop()
_, nilai, profil = result
profil = profil.set_index('Kategori').reindex(URUTAN_KATEGORI).reset_index()

st.divider()
st.subheader('4. Hasil prediksi nilai rapor')
sumber = 'Nilai aktual dari dataset (tanpa perubahan)'
st.caption(f'{sid} · Kelas {kelas} semester {sem} · {target["tahun"]} · {nama_model((algoritma,skenario))} · {jumlah_histori} semester histori')
nilai_df = pd.DataFrame({'Mata Pelajaran':[NAMA_MAPEL[m] for m in MAPEL],'Nilai Prediksi':[nilai[m] for m in MAPEL]})
st.metric('Rata-rata nilai prediksi (mapel tersedia)',format_nilai(nilai_df['Nilai Prediksi'].mean()))
# Nilai target aktual hanya digunakan setelah prediksi, untuk pembanding.
actual = hist.loc[hist.periode == t]
aktual_mapel = None
if not actual.empty:
    aktual_mapel = {m: float(actual.iloc[0][m]) if pd.notna(actual.iloc[0][m]) else np.nan for m in MAPEL}
    if kelas <= 2:
        aktual_mapel['ipas'] = np.nan
    nilai_df['Nilai Aktual'] = [aktual_mapel[m] for m in MAPEL]
    nilai_df['Selisih Absolut'] = (nilai_df['Nilai Prediksi'] - nilai_df['Nilai Aktual']).abs()
    nilai_df = nilai_df[['Mata Pelajaran','Nilai Aktual','Nilai Prediksi','Selisih Absolut']]
    st.caption('Nilai aktual di bawah adalah rapor pada semester target, bukan histori masukan.')
else:
    st.caption('Nilai aktual semester target belum tersedia. Hanya nilai prediksi yang ditampilkan.')
# Tidak menampilkan grafik batang per mata pelajaran.
tabel_nilai(nilai_df)
if kelas <= 2: st.caption('IPAS belum diajarkan: nilai dan kategori Sains tidak tersedia, bukan nol.')

if aktual_mapel is not None:
    profil_aktual = hitung_profil(aktual_mapel, kelas, sem, bundle['acuan_kategori']).set_index('Kategori').reindex(URUTAN_KATEGORI)
    profil['Nilai Aktual'] = profil_aktual['Nilai Prediksi'].to_numpy()
    profil['Label Aktual'] = profil_aktual['Label'].to_numpy()
if profil['Nilai Acuan'].isna().all():
    st.warning('Nilai acuan aktual penelitian untuk kelas dan semester target belum tersedia. Prediksi numerik tetap ditampilkan; label tidak ditentukan tanpa acuan.')
elif (profil['Nilai Prediksi'].notna() & profil['Nilai Acuan'].isna()).any():
    st.caption('Kategori yang belum mempunyai acuan aktual tidak diberi label.')

st.subheader('5. Profil capaian akademik siswa')
colors = {'Unggul':'#147D64','Baik':'#2358AA','Perlu Pendampingan':'#B76A17','Tidak tersedia':'#738096'}
for start in (0,3):
    for col,(_,r) in zip(st.columns(3),profil.iloc[start:start+3].iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f'**{r["Kategori"]}**')
                st.markdown(f'### {format_nilai(r["Nilai Prediksi"])}')
                st.markdown(f'<span style="font-weight:600;color:{colors[r["Label"]]}">{r["Label"]}</span>', unsafe_allow_html=True)
                st.caption(f'Acuan: {format_nilai(r["Nilai Acuan"])}')
st.markdown('#### Perbandingan nilai prediksi dan nilai acuan per kategori')
fig = go.Figure()
seri_grafik = [('Nilai Prediksi','Nilai prediksi','#2864BA','solid'),('Nilai Acuan','Nilai acuan aktual','#B76A17','dash')]
if aktual_mapel is not None:
    seri_grafik.append(('Nilai Aktual','Nilai aktual target','#147D64','dot'))
for col, nama, warna, dash in seri_grafik:
    # Jangan menghubungkan titik ketika kategori tidak tersedia.
    y = profil[col].where(profil['Nilai Prediksi'].notna()) if col == 'Nilai Acuan' else profil[col]
    fig.add_trace(go.Scatter(x=profil.Kategori,y=y,mode='lines+markers',name=nama,
                             line=dict(color=warna,width=3,dash=dash),marker=dict(size=8),connectgaps=False,
                             hovertemplate='%{x}: %{y:.2f}<extra>%{fullData.name}</extra>'))
fig.update_layout(height=390,yaxis=dict(range=[0,100],tickmode='array',tickvals=[0,50,100],fixedrange=True,title='Nilai'),xaxis=dict(title='Kategori capaian',categoryorder='array',categoryarray=URUTAN_KATEGORI),legend=dict(orientation='h',y=1.13),margin=dict(t=45,b=35,l=10,r=10))
st.plotly_chart(fig,use_container_width=True)
st.caption('Skala tetap 0–100 dengan tanda 0, 50, dan 100. Garis membandingkan kategori pada satu semester target, bukan tren antarsemester. Nilai yang tidak tersedia tidak dihubungkan.')
if ((profil['Nilai Prediksi'] < 0) | (profil['Nilai Prediksi'] > 100)).any():
    st.warning('Ada prediksi kategori di luar 0–100. Nilai asli model tetap dipertahankan dalam rincian; grafik dibatasi pada skala 0–100.')
# Tabel ringkasan prediksi dan acuan kategori dihapus dari layar.
st.caption('Label dihitung sebelum pembulatan: di bawah acuan = Perlu Pendampingan; acuan hingga acuan + 5 = Baik; di atas acuan + 5 = Unggul. Acuan berasal dari seluruh rapor aktual penelitian, menurut kelas dan semester target, digabung lintas tahun ajaran. Acuan tetap mengikuti ekspor notebook terbaru, bukan dihitung ulang dari file Excel yang diunggah.')
st.info('Hasil ini hanya informasi pendukung guru, bukan penilaian kemampuan tetap siswa atau pengganti rapor aktual.')

# Semua unduhan memuat ID siswa dari Excel, periode, dan kombinasi model; tanpa nama siswa.
def dengan_metadata(df):
    return df.assign(Kode_Siswa=sid,Kelas_Target=kelas,Semester_Target=sem,Tahun_Ajaran_Target=target['tahun'],Algoritma=algoritma,Skenario=skenario.upper(),Jumlah_Histori=jumlah_histori,Sumber_Acuan='Seluruh rapor aktual penelitian (kelas dan semester, lintas tahun ajaran)')[['Kode_Siswa','Kelas_Target','Semester_Target','Tahun_Ajaran_Target','Algoritma','Skenario','Jumlah_Histori','Sumber_Acuan']+list(df.columns)]
slug = f'{sid.replace(" ","_")}_{target["tahun"].replace("/","-")}_S{sem}_{algoritma.replace(" ","_")}_{skenario}'
x,y = st.columns(2)
x.download_button('Unduh prediksi nilai (CSV)',dengan_metadata(nilai_df).to_csv(index=False).encode('utf-8-sig'),f'prediksi_{slug}.csv','text/csv',use_container_width=True)
y.download_button('Unduh profil capaian (CSV)',dengan_metadata(profil).to_csv(index=False).encode('utf-8-sig'),f'profil_{slug}.csv','text/csv',use_container_width=True)

st.subheader('6. Rincian laporan per kategori profil capaian akademik siswa')
refs = acuan_mapel_target(bundle,kelas,sem)
detail = rincian_mapel(nilai,refs,kelas)
if aktual_mapel is not None:
    aktual_per_nama = {NAMA_MAPEL[m]: aktual_mapel[m] for m in MAPEL}
    detail['Nilai Aktual'] = detail['Mata Pelajaran'].map(aktual_per_nama)
for no,kat in enumerate(URUTAN_KATEGORI,1):
    r = profil.loc[profil.Kategori==kat].iloc[0]
    with st.container(border=True):
        st.markdown(f'**{no}. {kat}** · {r.Label}')
        a,b = st.columns(2)
        a.metric('Nilai kategori',format_nilai(r['Nilai Prediksi']))
        b.metric('Acuan kategori',format_nilai(r['Nilai Acuan']))
        kolom_detail = ['Mata Pelajaran'] + (['Nilai Aktual'] if aktual_mapel is not None else []) + ['Nilai Prediksi','Nilai Acuan Mapel','Label Mapel']
        tabel_nilai(detail.loc[detail.Kategori==kat, kolom_detail])
st.caption('Profil terdiri dari enam label kategori; penelitian tidak menetapkan satu label keseluruhan siswa.')
try:
    pdf = laporan_pdf(sid,target,profil,detail,sumber,algoritma,skenario,jumlah_histori)
    st.download_button('Unduh laporan prediksi (PDF)',pdf,f'laporan_{slug}.pdf','application/pdf',type='primary',use_container_width=True)
except ImportError:
    st.warning('Untuk unduh PDF, instal reportlab.')
except Exception:
    st.warning('PDF tidak dapat dibuat. Unduhan CSV tetap tersedia.')
