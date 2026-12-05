from pathlib import Path
from io import BytesIO
import hashlib
import joblib
import sklearn
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from engine import MAPEL, NAMA_MAPEL, KATEGORI, FITUR, baca_rapor, opsi_target, prediksi, periode_info, target_manual, riwayat_edit, acuan_mapel_target, rincian_mapel, laporan_pdf

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='Profil Capaian Akademik | SDIT Ulil Albab',page_icon='📘',layout='wide')
st.markdown('''<style>
.block-container{max-width:1150px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(110deg,#183A72,#2864BA);color:white;border-radius:18px;padding:28px 32px;margin-bottom:22px}
.hero h1{color:white;font-size:2rem;margin:0 0 8px;padding:0}.hero p{color:#E6EEFF;margin:0;line-height:1.5}
[data-testid="stMetric"]{border:1px solid #DDE6F4;border-radius:12px;padding:14px;background:#F7FAFF}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def muat_model(path,mtime):
    b=joblib.load(path) # hanya artefak lokal tepercaya hasil ekspor sendiri
    if b.get('schema')!=1 or b.get('algoritma')!='Random Forest' or b.get('skenario')!='long' or b.get('fitur')!=FITUR or set(b.get('models',{}))!=set(MAPEL):
        raise ValueError('Artefak tidak cocok dengan model Random Forest Long History penelitian.')
    if b['sklearn_version']!=sklearn.__version__:
        raise ValueError(f"Versi scikit-learn model {b['sklearn_version']}, aplikasi {sklearn.__version__}. Samakan versi sebelum prediksi.")
    return b

with st.sidebar:
    st.markdown('## 📘 Akademik SDIT')
    st.caption('Sistem pendukung pemantauan akademik')
    menu=st.radio('Navigasi',['Beranda','Prediksi Akademik'],label_visibility='collapsed')
    st.divider()
    st.markdown('**Random Forest · Long History**')
    st.caption('Penelitian Putri Qurratu Aini · Universitas Trunojoyo Madura')
    st.caption('Penggunaan terbatas untuk pihak sekolah yang berwenang.')

if menu=='Beranda':
    st.markdown('<div class="hero"><h1>Sistem Prediksi Profil Capaian Akademik Siswa</h1><p>SDIT Ulil Albab • Prediksi nilai rapor semester berikutnya berdasarkan dua semester riwayat akademik.</p></div>',unsafe_allow_html=True)
    st.subheader('Model terbaik: Random Forest Regression')
    st.write('Model dipilih berdasarkan rata-rata MAE validation terendah (2,8991) dari enam kombinasi Decision Tree, Random Forest, dan XGBoost pada skenario Short dan Long History. Skenario Long History menggunakan 60 fitur statistik dan dua penanda kondisi IPAS, dengan satu model regresi untuk setiap mata pelajaran.')
    st.caption('Hasil evaluasi penelitian pada test set (bukan pengukuran ulang data yang diunggah).')
    cols=st.columns(4)
    for c,(judul,nilai) in zip(cols,[('MAE','2,9179'),('RMSE','3,8666'),('R²','0,6257'),('Kesesuaian profil','74,13%')]): c.metric(judul,nilai)
    st.caption('Kesesuaian profil: 599 dari 808 pasangan label kategori valid. Kesesuaian label mata pelajaran: 71,58% (1.376 pasangan valid).')
    data=pd.DataFrame([('Random Forest – Long',2.8991,2.9179),('XGBoost – Long',2.9893,2.9837),('Random Forest – Short',3.0721,3.0610),('XGBoost – Short',3.1243,3.0932),('Decision Tree – Short',3.4010,3.4439),('Decision Tree – Long',3.4266,3.3842)],columns=['Model','Validation','Testing'])
    st.subheader('Perbandingan kinerja model')
    fig=px.bar(data.melt(id_vars='Model',var_name='Data',value_name='MAE'),x='MAE',y='Model',color='Data',barmode='group',orientation='h',color_discrete_sequence=['#1D4E92','#8BAEE3'],text_auto='.4f')
    fig.update_layout(height=390,yaxis={'categoryorder':'array','categoryarray':data.Model.tolist()[::-1]},legend_title_text='',margin=dict(l=10,r=15,t=10,b=10),xaxis_range=[0,4])
    st.plotly_chart(fig,use_container_width=True)
    st.subheader('Cara kerja sistem')
    for c,(n,j,d) in zip(st.columns(4),[('01','Riwayat akademik','Dua semester berturut-turut.'),('02','Pembentukan fitur','Last, Mean, Min, Max, Std, Trend dan penanda IPAS.'),('03','Prediksi nilai','Sepuluh Random Forest per mata pelajaran.'),('04','Profil capaian','Enam kategori dengan label berbasis acuan training.')]):
        with c:
            st.markdown(f'**{n} · {j}**'); st.write(d)
    st.subheader('Kategori capaian akademik')
    st.dataframe(pd.DataFrame([{'Kategori':k,'Mata pelajaran penyusun':', '.join(NAMA_MAPEL[m] for m in ms)} for k,ms in KATEGORI.items()]),hide_index=True,use_container_width=True)
    st.info('Prediksi merupakan gambaran awal, bukan nilai rapor resmi atau dasar tunggal keputusan akademik. IPAS belum diajarkan pada kelas 1–2.')
    st.stop()

st.markdown('<div class="hero"><h1>Prediksi Akademik</h1><p>Pilih siswa dan periode target untuk melihat estimasi nilai rapor dan profil capaian akademik.</p></div>',unsafe_allow_html=True)
model_path=BASE/'model_rf_long_v172.joblib'
if not model_path.is_file():
    model_path=BASE/'model_rf_long.joblib'
if not model_path.is_file():
    st.warning('Model belum tersedia. Jalankan isi export_model.py sebagai cell terakhir notebook penelitian, lalu salin model_rf_long.joblib ke folder aplikasi. Panduan lengkap tersedia di README.md.')
    st.stop()
try:
    bundle=muat_model(str(model_path),model_path.stat().st_mtime_ns)
except Exception as e:
    st.error(f'Model tidak dapat dimuat: {e}'); st.stop()

st.subheader('1. Pilih siswa dan target')
mode=st.radio('Sumber riwayat nilai',['Siswa dari dataset','Siswa baru / input manual'],horizontal=True)
actual=pd.DataFrame()
if mode=='Siswa dari dataset':
    with st.expander('Sumber data rapor',expanded=not (BASE/'data skripsi (2).xlsx').exists()):
        upload=st.file_uploader('Unggah Excel rapor (format penelitian)',type=['xlsx'])
        st.caption('Dataset lokal otomatis digunakan jika tersedia.')
    local=BASE/'data skripsi (2).xlsx'
    if upload is None and not local.exists():
        st.info('Unggah dataset atau gunakan mode input manual.'); st.stop()
    try:
        data_bytes=upload.getvalue() if upload is not None else local.read_bytes()
        digest=hashlib.sha256(data_bytes).hexdigest()
        if st.session_state.get('data_digest')!=digest:
            st.session_state['rapor']=baca_rapor(BytesIO(data_bytes))
            st.session_state['data_digest']=digest
        raw=st.session_state['rapor']
    except Exception as e:
        st.error(f'Data tidak dapat dibaca: {e}'); st.stop()
    if raw.empty: st.warning('Dataset kosong.'); st.stop()
    latest=raw.groupby('id_siswa',sort=False).tail(1).copy()
    latest['display']=latest.apply(lambda r: f"{r.nama_siswa if pd.notna(r.nama_siswa) and r.nama_siswa else 'Nama tidak tersedia'} — {r.id_siswa}",axis=1)
    names=latest.sort_values('display').set_index('id_siswa')['display'].to_dict()
    sid=st.selectbox('Nama siswa',list(names),format_func=names.get,key='siswa_'+digest)
    hist=raw[raw.id_siswa==sid].copy()
    nama=str(hist.iloc[-1].nama_siswa) if pd.notna(hist.iloc[-1].nama_siswa) else names[sid]
    opts=opsi_target(hist)
    if not opts:
        st.warning('Tidak ada dua semester berurutan untuk target hingga kelas 6 semester 2. Gunakan input manual bila memiliki riwayat lain.'); st.stop()
    left,right=st.columns(2)
    kelas=left.selectbox('Kelas target',sorted({o['kelas'] for o in opts}),key=f'kelas_{digest}_{sid}')
    filtered=[o for o in opts if o['kelas']==kelas]
    sem=right.selectbox('Semester target',sorted({o['semester'] for o in filtered}),key=f'sem_{digest}_{sid}_{kelas}')
    periods={o['periode']:o for o in filtered if o['semester']==sem}
    t=st.selectbox('Tahun ajaran target',list(periods),format_func=lambda p: periods[p]['tahun']+(' (historis)' if periods[p]['historis'] else ' (semester berikutnya)'),key=f'periode_{digest}_{sid}_{kelas}_{sem}')
    target=periods[t]
    prior=hist[hist.periode.isin([t-2,t-1])].sort_values('periode')
    actual=hist[hist.periode==t]
    identity=(mode,digest,str(sid),t)
    st.caption('Nilai riwayat diisi otomatis; kamu dapat mengubahnya tanpa mengubah Excel asli. Nilai target aktual tidak pernah menjadi input.')
else:
    nama=st.text_input('Nama siswa')
    a,b,c=st.columns(3)
    kelas=a.selectbox('Kelas target',[2,3,4,5,6],index=2)
    sem=b.selectbox('Semester target',[1,2])
    tahun=c.number_input('Tahun awal ajaran target',min_value=2000,max_value=2100,value=2026,step=1)
    target,prior=target_manual(kelas,sem,tahun)
    t=target['periode']
    identity=(mode,t,kelas)
    st.caption('Masukkan dua semester sebelumnya. Asumsi kenaikan kelas normal. Tidak membutuhkan nilai aktual semester target.')

st.markdown('#### Riwayat nilai yang akan digunakan')
prior=prior.reset_index(drop=True)
# Tombol reset menggunakan key baru, bukan memodifikasi widget yang sudah dibuat.
editor_id=hashlib.sha256(repr(identity).encode()).hexdigest()[:20]
reset_key='reset_'+editor_id
if st.button('Reset nilai ke awal',key='btn_'+editor_id):
    st.session_state[reset_key]=st.session_state.get(reset_key,0)+1
    st.session_state.pop('hasil',None)
original=pd.DataFrame({f'Semester {i+1}':[float(prior.iloc[i][m]) if pd.notna(prior.iloc[i][m]) else np.nan for m in MAPEL] for i in range(2)},index=MAPEL)
# Dua kolom numerik; nilai IPAS kelas 1–2 selalu tidak tersedia.
for i in range(2):
    r=prior.iloc[i]
    if int(r.tingkat)<=2: original.loc['ipas',f'Semester {i+1}']=np.nan
    st.caption(f"Riwayat {i+1}: Kelas {r.kelas}, semester {r.semester} • {r.tahun_ajaran}" + (' • IPAS belum diajarkan (abaikan isian IPAS kolom ini).' if int(r.tingkat)<=2 else ''))
edit_df=original.rename(index=NAMA_MAPEL).rename_axis('Mata Pelajaran')
edited=st.data_editor(edit_df,key=f'edit_{editor_id}_{st.session_state.get(reset_key,0)}',use_container_width=True,num_rows='fixed',disabled=['_index'],column_config={f'Semester {i+1}':st.column_config.NumberColumn(f'Kelas {prior.iloc[i].kelas} / Smt {prior.iloc[i].semester}',min_value=0,max_value=100,step=0.01,format='%.2f') for i in range(2)})
edited=edited.rename(index={v:k for k,v in NAMA_MAPEL.items()})
try:
    input_hist=riwayat_edit(prior,edited,manual=False)
except Exception as e:
    st.error(str(e)); st.stop()
changed=not np.allclose(input_hist[MAPEL].to_numpy(float),original.T[MAPEL].to_numpy(float),equal_nan=True)
sumber=('Input manual' if mode!='Siswa dari dataset' else ('Dataset (nilai riwayat diedit / simulasi)' if changed else 'Dataset (nilai riwayat asli)'))
if changed and mode=='Siswa dari dataset': st.warning('Mode simulasi: nilai riwayat telah diubah. Hasil bukan evaluasi terhadap riwayat aktual.')
if target['historis'] and not changed: st.info('Prediksi retrospektif; nilai semester target tidak masuk model. Ini bukan evaluasi test set independen.')
key=(identity,nama,kelas,sem,hashlib.sha256(input_hist[MAPEL].to_numpy(float).tobytes()).hexdigest(),model_path.stat().st_mtime_ns)
if st.button('Prediksi nilai akademik',type='primary',use_container_width=True):
    try:
        if not nama.strip(): raise ValueError('Isi nama siswa terlebih dahulu.')
        input_hist=riwayat_edit(prior,edited,manual=mode!='Siswa dari dataset')
        with st.spinner('Menghitung nilai dan profil capaian akademik...'):
            nilai,profil=prediksi(input_hist,target,bundle)
        st.session_state['hasil']=(key,nilai,profil)
    except Exception as e:
        st.session_state.pop('hasil',None); st.error(f'Prediksi gagal: {e}')
result=st.session_state.get('hasil')
if result is None or result[0]!=key:
    st.caption('Klik tombol prediksi setelah mengisi atau mengubah nilai.')
    st.stop()
_,nilai,profil=result
st.divider()
st.subheader('2. Hasil prediksi nilai rapor')
st.caption(f'{nama} · Kelas {kelas} semester {sem} · {target["tahun"]} · {sumber}')
nilai_df=pd.DataFrame({'Mata Pelajaran':[NAMA_MAPEL[m] for m in MAPEL],'Nilai Prediksi':[nilai[m] for m in MAPEL]})
st.metric('Rata-rata nilai prediksi (mapel tersedia)',f'{nilai_df["Nilai Prediksi"].mean():.2f}')
if not actual.empty and not changed and st.checkbox('Tampilkan nilai aktual sebagai pembanding (jika tersedia)'):
    nilai_df['Nilai Aktual']=[float(actual.iloc[0][m]) if not (m=='ipas' and kelas<=2) else np.nan for m in MAPEL]
    nilai_df['Selisih Absolut']=(nilai_df['Nilai Aktual']-nilai_df['Nilai Prediksi']).abs()
coltable,colchart=st.columns([1,1.3])
with coltable:
    st.dataframe(nilai_df,hide_index=True,use_container_width=True,column_config={k:st.column_config.NumberColumn(k,format='%.2f') for k in nilai_df.columns if k!='Mata Pelajaran'})
with colchart:
    chart=nilai_df.dropna(subset=['Nilai Prediksi'])
    fig=px.bar(chart,x='Nilai Prediksi',y='Mata Pelajaran',orientation='h',text_auto='.2f',color_discrete_sequence=['#2864BA'])
    fig.update_layout(height=400,yaxis={'autorange':'reversed'},xaxis_range=[0,100],margin=dict(l=5,r=15,t=5,b=5))
    st.plotly_chart(fig,use_container_width=True)
if kelas<=2: st.caption('IPAS belum diajarkan: nilai dan kategori Sains tidak tersedia, bukan nol.')

st.subheader('3. Profil capaian akademik siswa')
colors={'Unggul':'#147D64','Baik':'#2358AA','Perlu Pendampingan':'#B76A17','Tidak tersedia':'#738096'}
for group in [profil.iloc[:3],profil.iloc[3:]]:
    for col,(_,r) in zip(st.columns(3),group.iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f'**{r["Kategori"]}**')
                st.markdown(f'### {r["Nilai Prediksi"]:.2f}' if pd.notna(r['Nilai Prediksi']) else '### —')
                st.markdown(f'<span style="font-weight:600;color:{colors[r["Label"]]}">{r["Label"]}</span>',unsafe_allow_html=True)
                st.caption(f'Acuan: {r["Nilai Acuan"]:.2f}' if pd.notna(r['Nilai Acuan']) else 'Acuan tidak tersedia')
valid=profil.dropna(subset=['Nilai Prediksi']).copy()
fig=go.Figure()
# Bar chart avoids joining across structurally unavailable categories.
fig.add_trace(go.Bar(x=valid.Kategori,y=valid['Nilai Prediksi'],name='Nilai prediksi',marker_color=[colors[l] for l in valid.Label],text=valid['Nilai Prediksi'].round(2),textposition='outside'))
fig.add_trace(go.Scatter(x=valid.Kategori,y=valid['Nilai Acuan'],name='Nilai acuan training',mode='markers',marker=dict(color='#243B53',size=11,symbol='diamond')))
fig.update_layout(height=370,yaxis_range=[0,105],yaxis_title='Nilai',legend=dict(orientation='h',y=1.13),margin=dict(t=40,b=20,l=10,r=10))
st.plotly_chart(fig,use_container_width=True)
st.dataframe(profil,hide_index=True,use_container_width=True,column_config={k:st.column_config.NumberColumn(k,format='%.2f') for k in ['Nilai Prediksi','Nilai Acuan','Batas Unggul']})
st.caption('Label dihitung dari nilai sebelum pembulatan: di bawah acuan = Perlu Pendampingan; acuan hingga acuan + 5 = Baik; lebih dari acuan + 5 = Unggul. Acuan berasal dari data aktual training sesuai kelas dan semester target.')
st.info('Gunakan hasil ini sebagai informasi pendukung guru. Label prediksi bukan penilaian kemampuan tetap siswa dan tidak menggantikan evaluasi aktual.')
x,y=st.columns(2)
x.download_button('Unduh prediksi nilai (CSV)',nilai_df.to_csv(index=False).encode('utf-8-sig'),'prediksi_nilai.csv','text/csv',use_container_width=True)
y.download_button('Unduh profil capaian (CSV)',profil.to_csv(index=False).encode('utf-8-sig'),'profil_capaian.csv','text/csv',use_container_width=True)


st.subheader('4. Rincian laporan per kategori')
# CSV ini telah dihasilkan oleh Cell 60 notebook, bukan dihitung dari seluruh dataset.
acuan_csv=next((p for p in [BASE/'nilai_acuan_per_mapel.csv',BASE/'hasil_skripsi'/'nilai_acuan_per_mapel.csv'] if p.is_file()),None)
tabel=None
if acuan_csv is not None:
    try: tabel=pd.read_csv(acuan_csv,sep=';',decimal=',')
    except Exception as e: st.warning(f'CSV acuan mapel tidak dapat dibaca: {e}')
try: refs=acuan_mapel_target(bundle,kelas,sem,tabel)
except Exception as e:
    st.warning(f'Acuan mapel tidak dapat digunakan: {e}'); refs=acuan_mapel_target({'acuan_kategori':bundle['acuan_kategori']},kelas,sem)
detail=rincian_mapel(nilai,refs,kelas)
if any(pd.isna(refs[m]) for m in MAPEL if m!='ipas' or kelas>=3):
    st.caption('Acuan per mapel yang belum tersedia ditampilkan kosong. Untuk melengkapinya, salin nilai_acuan_per_mapel.csv dari folder hasil_skripsi notebook ke folder aplikasi. Acuan kategori tetap memakai model asli.')
for kat in ['Literasi Bahasa','Numerasi','Sains','Motorik','Seni','Sosial']:
    r=profil.loc[profil.Kategori==kat].iloc[0]
    with st.container(border=True):
        st.markdown(f'**{kat}** · {r.Label}')
        a,b=st.columns(2)
        a.metric('Nilai kategori',f'{r["Nilai Prediksi"]:.2f}' if pd.notna(r['Nilai Prediksi']) else '—')
        b.metric('Acuan kategori',f'{r["Nilai Acuan"]:.2f}' if pd.notna(r['Nilai Acuan']) else '—')
        st.dataframe(detail.loc[detail.Kategori==kat,['Mata Pelajaran','Nilai Prediksi','Nilai Acuan Mapel','Label Mapel']],hide_index=True,use_container_width=True,column_config={k:st.column_config.NumberColumn(k,format='%.2f') for k in ['Nilai Prediksi','Nilai Acuan Mapel']})
st.caption('Profil terdiri dari enam label kategori; penelitian tidak menetapkan satu label keseluruhan siswa.')
try:
    pdf=laporan_pdf(nama,target,profil,detail,sumber)
    st.download_button('Unduh laporan prediksi (PDF)',pdf,'laporan_prediksi_akademik.pdf','application/pdf',type='primary',use_container_width=True)
except ImportError:
    st.warning('Untuk unduh PDF, instal reportlab: python -m pip install reportlab')
except Exception as e:
    st.warning(f'PDF tidak dapat dibuat: {e}')
