import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pipeline import ROOT,ART,FEATURES,CAT,NUM,load_bundle,predict,encode

st.set_page_config(page_title='ChurnSight | Customer Intelligence',page_icon='◈',layout='wide')
TEAL='#3DDDC9'; BLUE='#70A5FF'; ORANGE='#FFB86B'; GRID='#24374F'
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 72% 0%,#172D43 0%,#0B1423 46%);}
.block-container{max-width:1440px;padding-top:2.0rem;padding-bottom:2rem;}
[data-testid="stSidebar"]{background:#101C2D;border-right:1px solid #22344A;}
[data-testid="stMetric"] {background:#132238;border:1px solid #2C405B;border-radius:13px;padding:17px 20px;min-height:112px;}
[data-testid="stMetricLabel"] p{color:#AFC4DE;font-size:.79rem;letter-spacing:.05em;}
[data-testid="stMetricValue"]{font-weight:720;color:#F2F7FF;}
h1,h2,h3{letter-spacing:-.03em;}
.hero{border:1px solid #2B475C;border-radius:20px;padding:24px 28px;background:linear-gradient(115deg,#133548,#15253C 70%);margin-bottom:21px;}
.eyebrow{font-size:11px;font-weight:750;color:#71F4DE;letter-spacing:.17em;text-transform:uppercase;}
.hero h1{font-size:38px;line-height:1.12;margin:8px 0;color:#F4FAFF;}
.hero p{color:#B8D1E4;margin:0;max-width:850px;line-height:1.65;}
.pill{display:inline-block;border:1px solid #40776E;color:#88ECD9;background:#174648;border-radius:30px;padding:5px 11px;font-size:11px;margin-top:12px;}
section[data-testid="stSidebar"] .stRadio label{padding:7px 4px;}
[data-testid="stDataFrame"]{border-radius:9px;}
div[data-testid="stForm"]{border:1px solid #2C405B;border-radius:13px;padding:14px;}
.stButton button,.stFormSubmitButton button{border-radius:10px;font-weight:700;}
</style>""",unsafe_allow_html=True)

@st.cache_data
def data():
    return pd.read_csv(ROOT/'data'/'telco.csv')
@st.cache_resource
def models():
    return load_bundle()
df=data()
bundle=models(); cfg=bundle[1]
def hero(tag,title,subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{tag}</div><h1>{title}</h1><p>{subtitle}</p><span class="pill">● REPRODUCIBLE ML PORTFOLIO</span></div>',unsafe_allow_html=True)
def style(fig, height=320):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
       height=height,margin=dict(l=12,r=12,t=18,b=12),font=dict(color='#D7E4F4',size=12),
       legend=dict(orientation='h',y=1.13),xaxis=dict(gridcolor=GRID),yaxis=dict(gridcolor=GRID))
    return fig
def chart(fig,h=320):
    st.plotly_chart(style(fig,h),width='stretch',config={'displayModeBar':False})
def segment(frame,column):
    g=frame.groupby(column,observed=True).Churn.agg(customers='size',churned=lambda s:(s=='Yes').sum()).reset_index()
    g['rate']=100*g.churned/g.customers
    return g.sort_values('rate')
def fmt(val):return f'{val:.1%}'
def metric_table():
    return pd.DataFrame([{'Model':k,**{x.upper():round(v[x],3) for x in ['auc','f1','precision','recall','accuracy']},'Threshold':round(v['threshold'],3)} for k,v in cfg['models'].items()])
with st.sidebar:
    st.markdown('### ◈ ChurnSight')
    st.caption('CUSTOMER INTELLIGENCE  /  LAB')
    page=st.radio('Explore',['01  Executive overview','02  Risk studio','03  Model laboratory','04  Methodology'],label_visibility='collapsed')
    st.divider()
    st.markdown('**CSC 3173 · Artificial Intelligence**')
    st.caption('University of Peradeniya · Geethika Piumal')
    st.caption('IBM Telco Customer Churn benchmark · Educational demonstration')
    st.markdown('🟢 Models loaded · Offline inference')
if page.startswith('01'):
    hero('01 / Customer portfolio','See churn before it happens.','Explore historical telecom customer outcomes and identify where retention teams could focus. Select a segment to investigate.')
    col1,col2,col3=st.columns(3)
    with col1: contract=st.multiselect('Contract',sorted(df.Contract.unique()),default=sorted(df.Contract.unique()))
    with col2: internet=st.multiselect('Internet service',sorted(df.InternetService.unique()),default=sorted(df.InternetService.unique()))
    with col3: tenure=st.slider('Tenure (months)',0,int(df.tenure.max()),(0,int(df.tenure.max())))
    f=df[df.Contract.isin(contract)&df.InternetService.isin(internet)&df.tenure.between(*tenure)]
    if f.empty: st.warning('No records match your filters. Adjust the filters.');st.stop()
    churned=f.Churn.eq('Yes'); total=len(f)
    for c,(label,v) in zip(st.columns(4),[('CUSTOMERS',f'{total:,}'),('HISTORICAL CHURN',fmt(churned.mean())),('CHURNED CUSTOMERS',f'{churned.sum():,}'),('AVG MONTHLY CHARGE',f'${f.MonthlyCharges.mean():,.2f}')]): c.metric(label,v)
    a,b=st.columns([1,1.5])
    with a:
        st.markdown('#### Customer outcomes')
        counts=f.Churn.value_counts().reindex(['No','Yes'],fill_value=0)
        fig=go.Figure(go.Pie(labels=['Retained','Churned'],values=counts.values,hole=.70,marker_colors=[TEAL,ORANGE],textinfo='percent'))
        fig.add_annotation(text=f'<b>{total:,}</b><br>records',showarrow=False,font_size=18)
        chart(fig)
    with b:
        st.markdown('#### Churn by contract')
        g=segment(f,'Contract')
        fig=px.bar(g,x='rate',y='Contract',orientation='h',text=g.rate.map(lambda x:f'{x:.1f}%'),color_discrete_sequence=[BLUE],hover_data=['customers','churned'])
        fig.update_xaxes(title='Historical churn rate (%)',range=[0,max(10,g.rate.max()*1.21)]);fig.update_yaxes(title=None);chart(fig)
    a,b=st.columns(2)
    with a:
        st.markdown('#### Tenure cohorts')
        temp=f.assign(Tenure=pd.cut(f.tenure,[-1,6,12,24,48,72],labels=['0–6','7–12','13–24','25–48','49–72']))
        g=segment(temp,'Tenure').sort_values('Tenure')
        fig=go.Figure(go.Scatter(x=g.Tenure.astype(str),y=g.rate,mode='lines+markers',fill='tozeroy',line=dict(color=TEAL,width=3),customdata=g.customers,hovertemplate='%{x} months<br>Churn %{y:.1f}%<br>N=%{customdata}<extra></extra>'))
        fig.update_yaxes(title='Churn rate (%)');fig.update_xaxes(title='Months');chart(fig)
    with b:
        st.markdown('#### Service and billing signals')
        key=st.selectbox('Compare segments',['InternetService','PaymentMethod','TechSupport','OnlineSecurity'],label_visibility='collapsed')
        g=segment(f,key)
        fig=px.bar(g,x='rate',y=key,orientation='h',text=g.rate.map(lambda x:f'{x:.1f}%'),color_discrete_sequence=[TEAL],hover_data=['customers','churned'])
        fig.update_xaxes(title='Churn rate (%)',range=[0,max(10,g.rate.max()*1.25)]);fig.update_yaxes(title=None);chart(fig,270)
    st.caption('Historical associations, not proof that a service or contract causes churn. Counts reflect the cleaned benchmark dataset, not live business records.')
elif page.startswith('02'):
    hero('02 / What-if analysis','Customer risk studio','Enter a fictional customer profile and compare model scores. No customer IDs, PII, or live accounts are required.')
    left,right=st.columns([1.25,1])
    with left:
        if 'profile_idx' not in st.session_state:st.session_state.profile_idx=0
        preset=st.selectbox('Scenario preset',['New month-to-month customer','Long-tenure contract customer','Custom profile'])
        examples={'New month-to-month customer':{'tenure':3,'Contract':'Month-to-month','InternetService':'Fiber optic','MonthlyCharges':85.0,'TotalCharges':255.0,'PhoneService':'Yes','MultipleLines':'No','PaymentMethod':'Electronic check','PaperlessBilling':'Yes'},
          'Long-tenure contract customer':{'tenure':60,'Contract':'Two year','InternetService':'DSL','MonthlyCharges':55.,'TotalCharges':3300.,'PhoneService':'Yes','MultipleLines':'No','PaymentMethod':'Bank transfer (automatic)','PaperlessBilling':'No'}}
        defaults={k:df[k].mode().iloc[0] for k in CAT}
        defaults.update({'tenure':12,'MonthlyCharges':65.,'TotalCharges':780.,'SeniorCitizen':0})
        defaults.update(examples.get(preset,{}))
        if st.session_state.get('last_preset')!=preset:
            for k in FEATURES:st.session_state['input_'+k]=defaults[k]
            st.session_state.last_preset=preset
        with st.form('prediction'):
            st.markdown('##### Account & billing')
            x,y=st.columns(2)
            with x:
                t=st.number_input('Tenure in months',0,72,step=1,key='input_tenure')
                charge=st.number_input('Monthly charge ($)',0.,200.,step=1.,key='input_MonthlyCharges')
                total=st.number_input('Total charges ($)',0.,15000.,step=10.,key='input_TotalCharges')
            with y:
                contract=st.selectbox('Contract',cfg['categories']['Contract'],key='input_Contract')
                payment=st.selectbox('Payment method',cfg['categories']['PaymentMethod'],key='input_PaymentMethod')
                paper=st.selectbox('Paperless billing',['Yes','No'],key='input_PaperlessBilling')
            st.markdown('##### Services & profile')
            x,y=st.columns(2); vals={}
            remaining=[c for c in CAT if c not in ['Contract','PaymentMethod','PaperlessBilling']]
            for i,k in enumerate(remaining):
                with (x if i%2==0 else y):
                    vals[k]=st.selectbox(k.replace('Service',' service').replace('Citizen',' citizen'),cfg['categories'][k],key='input_'+k)
            senior=st.selectbox('Senior citizen',[0,1],format_func=lambda v:'Yes' if v else 'No',key='input_SeniorCitizen')
            submitted=st.form_submit_button('Analyze churn risk',type='primary',width='stretch')
        vals.update(tenure=t,MonthlyCharges=charge,TotalCharges=total,Contract=contract,PaymentMethod=payment,PaperlessBilling=paper,SeniorCitizen=senior)
        if vals['PhoneService']=='No':vals['MultipleLines']='No phone service'
        elif vals['MultipleLines']=='No phone service':vals['MultipleLines']='No'
        for k in ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']:
            if vals['InternetService']=='No':vals[k]='No internet service'
            elif vals[k]=='No internet service':vals[k]='No'
        frame=pd.DataFrame([vals],columns=FEATURES)
    with right:
        st.markdown('#### Model signal')
        choice=st.radio('Prediction model',['XGBoost','MLP'],horizontal=True)
        score=float(predict(frame,bundle,choice)[0]); threshold=cfg['models'][choice]['threshold']; flagged=score>=threshold
        st.markdown('**Elevated churn signal**' if flagged else '**Below model alert threshold**')
        fig=go.Figure(go.Indicator(mode='gauge+number',value=score*100,number={'suffix':' / 100','font':{'size':36}},gauge={'axis':{'range':[0,100]},'bar':{'color':ORANGE if flagged else TEAL},'bgcolor':'#182E45','borderwidth':0,'threshold':{'line':{'color':'#FFFFFF','width':4},'thickness':.8,'value':threshold*100},'steps':[{'range':[0,threshold*100],'color':'#164A4B'},{'range':[threshold*100,100],'color':'#493848'}]}))
        chart(fig,255)
        st.caption(f'Alert cutoff {threshold:.3f}, selected using validation data. Scores are not calibrated probabilities.')
        a,b=st.columns(2)
        a.metric('XGBoost score',f'{predict(frame,bundle,"XGBoost")[0]:.1%}')
        b.metric('MLP score',f'{predict(frame,bundle,"MLP")[0]:.1%}')
        st.markdown('#### Local explanation')
        if choice=='XGBoost':
            import xgboost as xgb
            enc,cfg2,model,_=bundle
            mat=encode(frame,enc,cfg2['kept'])
            contrib=model.get_booster().predict(xgb.DMatrix(mat),pred_contribs=True)[0][:-1]
            groups={}
            for name,v in zip(cfg2['encoded_features'],contrib):
                raw=name.split('__',1)[-1]
                k=next((q for q in FEATURES if raw==q or raw.startswith(q+'_')),raw)
                groups[k]=groups.get(k,0.)+float(v)
            exp=pd.DataFrame({'feature':list(groups),'signal':list(groups.values())}); exp=exp.loc[exp.signal.abs().nlargest(7).index].sort_values('signal')
            fig=go.Figure(go.Bar(x=exp.signal,y=exp.feature,orientation='h',marker_color=[ORANGE if v>0 else TEAL for v in exp.signal]))
            fig.update_xaxes(title='Contribution to log-odds');chart(fig,275)
            st.caption('TreeSHAP contributions: orange increases the score; teal decreases it. Associations, not causal effects.')
        else:
            st.info('Local TreeSHAP explanations are available for XGBoost. Global feature importance is shown in the Model laboratory.')
        st.markdown('#### Retention action ideas')
        if flagged:st.write('Review the customer’s service experience and billing preferences; consider a suitable contract or support offer.')
        else:st.write('Continue routine engagement. A below-threshold score does not guarantee retention.')
        st.caption('Illustrative actions for a human reviewer. Do not use this demonstration for real customer decisions.')
elif page.startswith('03'):
    hero('03 / Evidence & evaluation','Model laboratory','Compare the original coursework outcomes with a revised validation-based evaluation. Models share the same cleaned data, features and split.')
    best=max(cfg['models'],key=lambda m:cfg['models'][m]['auc'])
    for c,(k,v) in zip(st.columns(4),[('BEST ROC-AUC',f"{cfg['models'][best]['auc']:.3f}"),('TEST RECORDS',f"{cfg['counts']['test']:,}"),('VALIDATION RECORDS',f"{cfg['counts']['validation']:,}"),('FEATURES',str(len(cfg['kept'])))]):c.metric(k,v)
    st.markdown('#### Re-evaluated models')
    st.dataframe(metric_table(),hide_index=True,width='stretch')
    a,b=st.columns(2)
    with a:
        st.markdown('#### ROC comparison')
        fig=go.Figure()
        for (k,v),color in zip(cfg['models'].items(),[TEAL,BLUE]):fig.add_scatter(x=v['roc']['fpr'],y=v['roc']['tpr'],name=f"{k} · {v['auc']:.3f}",mode='lines',line=dict(color=color,width=3))
        fig.add_scatter(x=[0,1],y=[0,1],name='Chance',mode='lines',line=dict(color='#71839C',dash='dash'));fig.update_xaxes(title='False positive rate');fig.update_yaxes(title='True positive rate');chart(fig)
    with b:
        st.markdown('#### Precision–recall comparison')
        fig=go.Figure()
        for (k,v),color in zip(cfg['models'].items(),[TEAL,BLUE]):fig.add_scatter(x=v['pr']['recall'],y=v['pr']['precision'],name=f"{k} · AP {v['average_precision']:.3f}",mode='lines',line=dict(color=color,width=3))
        fig.update_xaxes(title='Recall');fig.update_yaxes(title='Precision');chart(fig)
    a,b=st.columns(2)
    for c,(name,v) in zip([a,b],cfg['models'].items()):
        with c:
            st.markdown(f'#### {name} confusion matrix')
            fig=px.imshow(v['confusion'],x=['Predicted retained','Predicted churn'],y=['Actual retained','Actual churn'],text_auto=True,color_continuous_scale=['#132238','#39CDBB'])
            chart(fig,300)
    st.markdown('#### Global XGBoost feature importance')
    imp=pd.DataFrame(cfg['importance']).head(10).sort_values('auc_drop')
    fig=px.bar(imp,x='auc_drop',y='feature',orientation='h',color_discrete_sequence=[TEAL]);fig.update_xaxes(title='Validation ROC-AUC decrease when shuffled');fig.update_yaxes(title=None);chart(fig,370)
    st.caption('Permutation importance indicates model reliance on a feature; correlated features may share importance.')
    with st.expander('Original August 2026 coursework results (reported, not reevaluated)'):
        st.dataframe(pd.DataFrame([['XGBoost',.53,.78,.63,.839,.75],['MLP',.51,.80,.62,.837,.74]],columns=['Model','Precision','Recall','F1','ROC-AUC','Accuracy']),hide_index=True)
        st.warning('Original decision cutoffs were selected on the test set. The portfolio retraining uses a validation-only cutoff, retains the prior selected hyperparameters, and reports a separate result on the benchmark test partition. This is not a new external validation cohort.')
else:
    hero('04 / Under the hood','From notebook to application','CSC 3173 • Artificial Intelligence • Programming Assignment 01 (2024/25). Original coursework developed in Google Colab; portfolio app is a later extension.')
    st.markdown('### Reproducible workflow')
    st.code('Raw benchmark → clean records → stratified train / validation / test\n→ fit preprocessing on train → weighted model training\n→ tune cutoff on validation → frozen test evaluation → saved inference',language=None)
    st.markdown('### Model configuration')
    st.write('XGBoost: 200 estimators, depth 3, learning rate 0.05, subsample 0.9, colsample_bytree 0.8, min child weight 3. MLP: 64-unit ReLU hidden layer, dropout 0.3, sigmoid output, Adam 0.001 and early stopping. Both reuse coursework-selected settings.')
    st.markdown('### What was improved')
    st.write('The original notebook evaluated class weighting, SMOTE, SMOTETomek, engineered features, hyperparameter optimization and exploratory CatBoost. This dashboard retains the two required models, fits preprocessing on training only, selects thresholds on validation data and separates historical coursework scores from the new evaluation.')
    st.markdown('### Limitations & responsible use')
    st.write('The IBM Telco benchmark is a historical educational dataset, not a production telecom feed. The class-weighted scores are uncalibrated, the dataset was previously explored, and fairness, temporal drift and independent external validation have not been established. No personal customer identifiers are included in the dashboard data. Human review is required for real retention actions.')
    st.caption('Designed and developed as a portfolio extension of Geethika Piumal’s AI coursework.')
st.divider()
st.caption('CHURNSIGHT · ML PORTFOLIO LAB  |  Educational dataset and demonstration, not a deployed business decision system.')
