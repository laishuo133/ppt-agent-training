import hashlib,json,unicodedata
from pathlib import Path
import pymupdf
e=Path(__file__).resolve().parents[1]/'eval'
cases=json.loads((e/'benchmark-20.json').read_text())['cases']
authors={
'mobilenet':'Mark Sandler|Andrew Howard|Menglong Zhu|Andrey Zhmoginov|Liang-Chieh Chen',
'subword':'Rico Sennrich|Barry Haddow|Alexandra Birch',
'fpn':'Tsung-Yi Lin|Piotr Dollár|Ross Girshick|Kaiming He|Bharath Hariharan|Serge Belongie',
'maskrcnn':'Kaiming He|Georgia Gkioxari|Piotr Dollár|Ross Girshick',
'paper211':'Yuntao Shou|Xiangyong Cao|Peiqiang Yan|Qiaohui|Qian Zhao|Deyu Meng',
'paper107':'Yizhou Liu|Ziming Liu|Jeff Gore',
'paper112':'Zhenyi Zhang|Tiejun Li|Peijie Zhou',
'paper396':'Ziheng Chen|Yue Song|Gaowen Liu|Ramana Rao Kompella|Xiao-Jun Wu|Nicu Sebe'}
orgs={
'mobilenet':['Google'],'subword':['University of Edinburgh'],
'fpn':['Facebook AI Research|FAIR','Cornell University','Cornell Tech'],'maskrcnn':['Facebook AI Research|FAIR'],
'paper280':['Tianjin University'],
'paper213':['University of Chinese Academy of Sciences|UCAS','Institute of Automation Chinese Academy of Sciences|Institute of Automation CAS|CASIA'],
'paper211':['Xi’an Jiaotong University|XJTU','China Telecom','Macau University of Science and Technology|Macao University of Science and Technology|MUST','Pazhou Lab'],
'paper194':['Xidian University','Hunan University'],
'paper458':['Indian Institute of Technology Kharagpur|IIT Kharagpur|IIT KGP','Indo Korea Science and Technology Center|IKST'],
'paper107':['Massachusetts Institute of Technology|MIT'],
'paper246':['Huawei','University of Science and Technology of China|USTC'],
'paper370':['Stony Brook University|Stony Brook','Massachusetts General Hospital|MGH','Harvard Medical School|HMS','Stanford University|Stanford'],
'paper314':['Mila','McGill University|McGill','Kumo AI','Imperial College London|Imperial College','Université de Montréal|University of Montreal|UdeM','CIFAR','Stanford University|Stanford','University of Oxford|Oxford'],
'paper297':['GIST|Gwangju Institute of Science and Technology'],'paper333':['KAIST|Korea Advanced Institute of Science and Technology'],
'paper235':['Université Paris Cité|University of Paris Cité|Paris Cité','CNRS','Université de Lille|University of Lille','Univ Bordeaux|Université de Bordeaux|University of Bordeaux','INRIA','Bordeaux INP','Heriot-Watt University|Heriot-Watt'],
'paper112':['Peking University|PKU','AI for Science Institute|AISI'],
'paper436':['UNIST|Ulsan National Institute of Science and Technology','Seoul National University|SNU'],
'paper396':['University of Trento|UniTrento','Cisco','Jiangnan University'],
'paper466':['Virginia Tech','Hong Kong University|University of Hong Kong|HKU','USTC|University of Science and Technology of China','CAIR|HKISI|Hong Kong Institute of Science and Innovation','University of Adelaide']}
def norm(t):return ''.join(c for c in unicodedata.normalize('NFKD',t).casefold() if c.isalnum())
truth={}
for key,v in cases.items():
    names=authors[key].split('|') if key in authors else v['authors']
    with pymupdf.open(e.parent/'papers'/(key+'.pdf')) as pdf:
        t=norm(pdf[0].get_text())
    assert norm(v['title']) in t,key
    where=[t.find(norm(x)) for x in names]
    assert min(where)>=0 and where==sorted(where),(key,where)
    for group in orgs[key]:
        assert any(norm(x) in t for x in group.split('|')),(key,group)
    truth[key]=dict(title=v['title'],authors=names,affiliations=[x.split('|') for x in orgs[key]])
(e/'paper-truth.json').write_text(json.dumps(truth,ensure_ascii=False,indent=2))
plan=dict(seed=42,mode='normal',primary='Explicit delivery with valid editable single slide, paired by paper',test='two-sided exact McNemar, alpha=0.05',sensitivity='16 non-anchor papers',secondary='descriptive strata and paired bootstrap percentiles; paired sign test on untied visual comparisons',fidelity='All title characters, full ordered names and all organization groups in editable text. NFKD and case-folded alphanumerics. Departments and locations excluded. Short organization names must be independent tokens.',judge='qwen3.5:35b-a3b-q4_K_M',temperature=0,judge_rule='Two independent stateless calls per valid pair in reverse orders. Each dimension and overall require concordant preference across swaps, otherwise tie. Each call overall = higher sum across three dimensions.',files={f:hashlib.sha256((e/f).read_bytes()).hexdigest() for f in ['contract.json','protocol.json','benchmark-20.json','training-index.json','paper-truth.json']})
(e/'analysis-plan.json').write_text(json.dumps(plan,indent=2))
