from pathlib import Path
from html import escape
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

ROOT=Path(__file__).resolve().parent
CAT=['HomeTeam','AwayTeam']
NUM=['HomeAvgScored','HomeAvgConceded','AwayAvgScored','AwayAvgConceded']
COLS=CAT+NUM
LABEL={'H':'Home win','D':'Draw','A':'Away win'}
st.set_page_config(page_title='PredictKick | Match Lab',page_icon='⚽',layout='wide')
st.markdown('''<style>
.stApp{background:radial-gradient(ellipse at 90% 0%,#17372d 0%,transparent 35%),#090f1a;color:#edf3f8}
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:2.5rem}
[data-testid="stHeader"]{background:transparent}
.brand{font-size:29px;font-weight:800;letter-spacing:-1.5px}.brand b{color:#69ef9c}.tag{color:#9cabbc;font-size:12px;letter-spacing:1px}
.hero{position:relative;overflow:hidden;background:linear-gradient(110deg,#172b29,#101c2b);border:1px solid #30433f;border-radius:22px;padding:32px;margin:24px 0}
.hero h1{font-size:clamp(30px,5vw,48px);letter-spacing:-2px;line-height:1.05;margin:12px 0;color:#f1f8f5}.hero p{color:#afc2c1;max-width:510px;margin:0}.eyebrow{color:#69ef9c;font-size:11px;letter-spacing:2px;font-weight:800}.pitch{position:absolute;right:-30px;top:22px;width:240px;height:150px;border:2px solid #83d9a533;border-radius:12px;transform:rotate(-17deg);pointer-events:none}.pitch:before{content:'';position:absolute;left:50%;height:100%;border-left:2px solid #83d9a533}.pitch:after{content:'';position:absolute;left:calc(50% - 30px);top:calc(50% - 30px);width:60px;height:60px;border:2px solid #83d9a533;border-radius:50%}
.tile{background:#111c2a;border:1px solid #27374a;border-radius:16px;padding:18px;min-height:110px}.tile .label{font-size:11px;color:#a3b3c5;letter-spacing:1px;text-transform:uppercase}.tile .value{font-size:29px;font-weight:800;margin:6px 0;color:#f0f6fb}.tile .sub{font-size:12px;color:#91a3b5}.result{background:linear-gradient(115deg,#153c2e,#142233);border:1px solid #327452;border-radius:19px;padding:22px;margin:18px 0}.result h2{font-size:32px;margin:5px 0;color:#e9fff0}.stButton>button{background:#69ef9c;color:#092014;border:0;border-radius:11px;font-weight:800;min-height:48px}.stButton>button:hover{background:#a0ffc3;color:#092014}.track{height:8px;background:#29394a;border-radius:8px;overflow:hidden;margin-top:10px}.fill{height:100%;border-radius:8px}.foot{color:#91a3b5;font-size:12px;margin-top:24px}.vs{text-align:center;color:#9aabbb;font-weight:800;padding-top:38px}@media(max-width:700px){.pitch{display:none}.hero{padding:22px}.vs{padding:0}}

.stApp{background:#070c12}.hero{min-height:270px;display:flex;flex-direction:column;justify-content:center;background-image:linear-gradient(90deg,#080f17 5%,#080f17ee 29%,#080f1760 72%,#080f1730),url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMDAwIDQyMCI+PGRlZnM+PGxpbmVhckdyYWRpZW50IGlkPSJza3kiIHgyPSIwIiB5Mj0iMSI+PHN0b3Agc3RvcC1jb2xvcj0iIzA0MDkxMCIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iIzE3M2IzNCIvPjwvbGluZWFyR3JhZGllbnQ+PGxpbmVhckdyYWRpZW50IGlkPSJncmFzcyIgeDI9IjAiIHkyPSIxIj48c3RvcCBzdG9wLWNvbG9yPSIjMTgzZDMwIi8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjNGI4MDUxIi8+PC9saW5lYXJHcmFkaWVudD48cmFkaWFsR3JhZGllbnQgaWQ9Imdsb3ciPjxzdG9wIHN0b3AtY29sb3I9IiNkOWZmZTQiIHN0b3Atb3BhY2l0eT0iLjg1Ii8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjYTdmZmNkIiBzdG9wLW9wYWNpdHk9IjAiLz48L3JhZGlhbEdyYWRpZW50PjxwYXR0ZXJuIGlkPSJzZWF0cyIgd2lkdGg9IjEzIiBoZWlnaHQ9IjgiIHBhdHRlcm5Vbml0cz0idXNlclNwYWNlT25Vc2UiPjxyZWN0IHdpZHRoPSI4IiBoZWlnaHQ9IjMiIGZpbGw9IiM2YjhjODUiIG9wYWNpdHk9Ii4zNSIvPjwvcGF0dGVybj48L2RlZnM+PHJlY3Qgd2lkdGg9IjEwMDAiIGhlaWdodD0iNDIwIiBmaWxsPSJ1cmwoI3NreSkiLz48cGF0aCBkPSJNMCAxMDcgUTUwMCAtNTAgMTAwMCAxMDcgTDEwMDAgMjc2IFE1MDAgMTQwIDAgMjc2WiIgZmlsbD0iIzExMWYyYiIvPjxwYXRoIGQ9Ik0wIDEzMCBRNTAwIDggMTAwMCAxMzAgTDEwMDAgMjUwIFE1MDAgMTYwIDAgMjUwWiIgZmlsbD0idXJsKCNzZWF0cykiLz48ZyBmaWxsPSJub25lIiBzdHJva2U9IiM3NThlOGMiIG9wYWNpdHk9Ii4zOCI+PHBhdGggZD0iTTAgMTIzIFE1MDAgMCAxMDAwIDEyM00wIDE1NSBRNTAwIDM1IDEwMDAgMTU1TTAgMTkwIFE1MDAgODAgMTAwMCAxOTBNMCAyMzAgUTUwMCAxMTAgMTAwMCAyMzAiLz48L2c+PHBhdGggZD0iTTI1MCAyNTIgTDc1MCAyNTIgMTAwMCA0MjAgMCA0MjBaIiBmaWxsPSJ1cmwoI2dyYXNzKSIvPjxnIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2I2ZTViOSIgc3Ryb2tlLXdpZHRoPSIyIiBvcGFjaXR5PSIuNjUiPjxwYXRoIGQ9Ik0zMDAgMjY0IEw3MDAgMjY0IDkyNSA0MDUgNzUgNDA1WiBNNTAwIDI2NFY0MDUgTTIwMCAzMzBIMzQwTDM5MCAyNjQgTTgwMCAzMzBINjYwTDYxMCAyNjQiLz48ZWxsaXBzZSBjeD0iNTAwIiBjeT0iMzMzIiByeD0iNjgiIHJ5PSIzMCIvPjwvZz48ZyBmaWxsPSJ1cmwoI2dsb3cpIj48ZWxsaXBzZSBjeD0iMTkwIiBjeT0iOTAiIHJ4PSIyMDAiIHJ5PSIxMDUiLz48ZWxsaXBzZSBjeD0iODEwIiBjeT0iOTAiIHJ4PSIyMDAiIHJ5PSIxMDUiLz48L2c+PGcgZmlsbD0iI2UxZmZmMCI+PHJlY3QgeD0iMTM1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTM1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTM1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTUwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTUwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTUwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTY1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTY1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTY1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTgwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTgwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTgwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTk1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTk1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMTk1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjEwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjEwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjEwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjI1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjI1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjI1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjQwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjQwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iMjQwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzU1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzU1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzU1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzcwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzcwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzcwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzg1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzg1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iNzg1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODAwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODAwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODAwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODE1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODE1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODE1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODMwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODMwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODMwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODQ1IiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODQ1IiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODQ1IiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODYwIiB5PSI3MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODYwIiB5PSI4MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PHJlY3QgeD0iODYwIiB5PSI5MCIgd2lkdGg9IjEwIiBoZWlnaHQ9IjYiIHJ4PSIyIi8+PC9nPjxwYXRoIGQ9Ik0xNzAgMTA1TDI4MCAyODBINTBaIE04MzAgMTA1TDk1MCAyODBINzIwWiIgZmlsbD0iI2M1ZmZlNSIgb3BhY2l0eT0iLjAzNSIvPjwvc3ZnPg==");background-position:center;background-size:cover;border:1px solid #30483b;border-radius:18px;padding:38px}.hero h1{font-size:clamp(34px,5vw,54px);max-width:650px}.pitch{display:none}.brand{letter-spacing:-1px}.tile{background:linear-gradient(145deg,#14211f,#0e1721);border-color:#293e38}.tile .value{font-variant-numeric:tabular-nums}.result{border-left:4px solid #baff70}.stButton>button{background:#baff70;color:#101a0d}.stButton>button:hover{background:#dbffa9}.formcard{border:1px solid #2a4039;background:#101b20;border-radius:14px;padding:15px 18px;margin:12px 0;color:#c9dbd4}.formcard strong{color:#baff70;font-size:21px}.formcard span{font-size:12px;color:#9bb0a7}.formline{display:flex;justify-content:space-between;gap:12px;margin-top:8px}.tag{letter-spacing:2px}.eyebrow{color:#baff70}
@media(max-width:700px){.hero{padding:24px;min-height:240px;background-position:65% center}}
</style>''',unsafe_allow_html=True)

def pipeline():
    return Pipeline([('prep',ColumnTransformer([('teams',OneHotEncoder(handle_unknown='ignore'),CAT),('stats',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM)])),('classifier',LogisticRegression(max_iter=1000))])

@st.cache_resource(show_spinner='Preparing match model…')
def load_model(path,version):
    d=pd.read_csv(path); required=['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR']; d=d[required].copy()
    d['Date']=pd.to_datetime(d.Date,dayfirst=True,errors='coerce')
    for c in ['FTHG','FTAG']: d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.dropna().drop_duplicates(); d=d[d.FTR.isin(LABEL)].sort_values('Date').reset_index(drop=True)
    if len(d)<20: raise ValueError('Not enough matches.')
    hist={}; rows=[]
    def avg(t):
        v=hist.get(t,[])[-5:]; return np.mean(v,axis=0) if v else [0.,0.]
    for m in d.itertuples():
        h,a=m.HomeTeam,m.AwayTeam; hs,hc=avg(h); aws,awc=avg(a)
        rows.append(dict(zip(COLS,[h,a,hs,hc,aws,awc])))
        hist.setdefault(h,[]).append((m.FTHG,m.FTAG)); hist.setdefault(a,[]).append((m.FTAG,m.FTHG))
    X=pd.DataFrame(rows); y=d.FTR; n=int(len(d)*.8)
    ev=pipeline().fit(X.iloc[:n],y.iloc[:n]); base=DummyClassifier(strategy='most_frequent').fit(X.iloc[:n],y.iloc[:n])
    accuracy=accuracy_score(y.iloc[n:],ev.predict(X.iloc[n:])); baseline=accuracy_score(y.iloc[n:],base.predict(X.iloc[n:]))
    return pipeline().fit(X,y),{t:avg(t) for t in hist},len(d),accuracy,baseline,d.Date.max().date()

def tile(label,value,sub='',pct=None,color='#69ef9c'):
    bar='' if pct is None else f'<div class="track"><div class="fill" style="width:{pct:.4f}%;background:{color}"></div></div>'
    st.markdown(f'<div class="tile"><div class="label">{escape(label)}</div><div class="value">{escape(str(value))}</div><div class="sub">{escape(sub)}</div>{bar}</div>',unsafe_allow_html=True)

st.markdown('<div class="brand">⚽ Predict<b>Kick</b></div><div class="tag">MATCH LAB &nbsp; / &nbsp; ELITE ANALYTICS</div><div class="hero"><div class="pitch"></div><div class="eyebrow">MATCH OUTCOME PREDICTOR</div><h1>Under the lights.<br>Beyond the score.</h1><p>Explore match probabilities and team form with a machine learning model trained on historical football results.</p></div>',unsafe_allow_html=True)
path=ROOT/'E0.csv'
if not path.exists():
    st.error('Copy your existing E0.csv into the same folder as App.py, then refresh.'); st.stop()
try: model,stats,count,acc,base,last=load_model(str(path),path.stat().st_mtime)
except Exception as e: st.error(f'Unable to load model: {e}'); st.stop()
teams=sorted(stats)
st.caption(f'Historical dataset through {last} · Not live match data')
st.subheader('01 / Select a matchup')
a,b,c=st.columns([5,1,5]); home=a.selectbox('Home team',teams); b.markdown('<div class="vs">VS</div>',unsafe_allow_html=True); away=c.selectbox('Away team',[t for t in teams if t!=home])
for col,team in [(a,home),(c,away)]:
    scored,conceded=stats[team]
    col.markdown(f'<div class="formcard"><span>RECENT FORM · UP TO 5 MATCHES</span><div class="formline"><div><strong>{scored:.2f}</strong><br><span>Goals scored / match</span></div><div><strong>{conceded:.2f}</strong><br><span>Goals conceded / match</span></div></div></div>',unsafe_allow_html=True)
if st.button('Predict match →',use_container_width=True):
    h=stats[home]; a=stats[away]; x=pd.DataFrame([dict(zip(COLS,[home,away,*h,*a]))]); p=model.predict_proba(x)[0]; probs=dict(zip(model.classes_,p)); outcome=max(probs,key=probs.get)
    st.session_state['result']=(home,away,outcome,probs)
    hist=st.session_state.get('history',[]); hist.insert(0,{'Home':home,'Away':away,'Prediction':LABEL[outcome]}); st.session_state['history']=hist[:10]
if 'result' in st.session_state:
    h,a,o,p=st.session_state['result']
    if (h,a)==(home,away):
        st.subheader('02 / Prediction analysis'); st.markdown(f'<div class="result"><div class="eyebrow">MOST LIKELY OUTCOME</div><h2>{LABEL[o]}</h2>{escape(h)} vs {escape(a)}</div>',unsafe_allow_html=True)
        for col,k,color in zip(st.columns(3),['H','D','A'],['#69ef9c','#e7b86c','#7faaff']):
            with col: tile(LABEL[k],f'{p.get(k,0):.1%}',pct=100*p.get(k,0),color=color)
        st.caption('Model-estimated probabilities, not guarantees.')
st.divider(); st.subheader('03 / Model performance')
for col,label,v,sub in zip(st.columns(3),['Matches','Model accuracy','Baseline accuracy'],[count,f'{acc:.2%}',f'{base:.2%}'],['Historical dataset','Chronological 80/20 holdout','Majority-class classifier']):
    with col: tile(label,v,sub)
if st.session_state.get('history'):
    with st.expander('Recent predictions'): st.dataframe(pd.DataFrame(st.session_state['history']),hide_index=True,use_container_width=True)
with st.expander('Methodology'): st.write('Logistic Regression with team identity and average goals scored/conceded over up to five prior matches. Evaluation uses a chronological split; the demo model is refitted on all historical matches. Predictions are not live or independently validated for future seasons.')
st.markdown('<div class="foot">PREDICTKICK / ACADEMIC MACHINE LEARNING PROJECT</div>',unsafe_allow_html=True)
