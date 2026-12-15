"""Pure recommendation engine. Inputs are normalized by the service layer."""
from statistics import mean, pstdev
from math import isfinite

VERSION = 'study-v5'
G3 = {f'{letter}{n}': n for n, letter in enumerate('AABBCCDEF', 1)}
G2 = {str(n): n for n in range(1, 7)}
CONVERSION = {1:1,2:1,3:1,4:2,5:2,6:2,7:3,8:4,9:5}
HEALTH_WEIGHTS = dict(performance=35, trend=20, goals=20, consistency=15, forecast=10)
PRIORITY_WEIGHTS = dict(weakness=25, goal_gap=25, decline=15, aggregate=15, forecast_risk=10, volatility=5, urgency=5)


def clamp(x):
    return max(0, min(100, x))


def weighted(values, weights):
    valid = [(v, weights[k]) for k,v in values.items() if v is not None]
    return sum(v*w for v,w in valid)/sum(w for _,w in valid) if valid else None


def points(value, level):
    return (G2 if level == 'G2' else G3).get(str(value).strip().upper())


def label(n, level):
    return next(k for k,v in (G2 if level == 'G2' else G3).items() if v == n)


def performance(n, level):
    return 100*( (6 if level == 'G2' else 9)-n)/(5 if level == 'G2' else 8)


def category(name):
    n = name.lower()
    if n in ('english','english language'): return 'english'
    if n in ('chinese','malay','tamil','higher chinese','higher malay','higher tamil','mother tongue'): return 'language'
    if 'math' in n: return 'math'
    if any(x in n for x in ('science','biology','chemistry','physics')): return 'science'
    if any(x in n for x in ('humanities','history','geography','literature','social studies')): return 'humanities'
    if 'account' in n: return 'accounts'
    if 'computing' in n: return 'computing'
    return 'coursework'


STRATEGIES = {
 'english': ['Practise timed comprehension and writing.', 'Review feedback and keep a vocabulary journal.'],
 'language': ['Use spaced vocabulary recall and oral practice.', 'Practise comprehension and composition.'],
 'math': ['Complete topical exercises and show working.', 'Keep a mistake journal and retry incorrect questions.'],
 'science': ['Recall concepts and explain them without notes.', 'Practise application questions and structured responses.'],
 'humanities': ['Practise evidence evaluation and structured answers.', 'Review feedback on source-based and essay questions.'],
 'accounts': ['Practise double-entry bookkeeping and transaction classification.', 'Prepare financial statements and check errors.'],
 'computing': ['Practise algorithm tracing, coding and debugging.', 'Explain solutions and test edge cases.'],
 'coursework': ['Plan practical tasks and review theory.', 'Use feedback to improve work and track milestones.']}


def aggregate(rows, stream, r2=None):
    """Indicative school planning aggregates, not admissions eligibility."""
    from itertools import combinations
    elm = stream in ('G2','SBB')
    candidates = {}
    for s in rows:
        if s['latest'] is None or s['name'].lower() in ('cca','religious knowledge'): continue
        if not elm and s['level'] != 'G3': continue
        n = s['name'].lower(); c = category(n)
        key = 'mother tongue' if c == 'language' else 'english' if c == 'english' else 'mathematics' if n in ('math','mathematics','e-math','elementary mathematics') else n
        p = CONVERSION[s['latest']] if elm and s['level']=='G3' else s['latest']
        if key not in candidates or p < candidates[key][0]: candidates[key]=(p,c,n)
    vals=list(candidates.values())
    def best(size, condition):
        return min((sum(v[0] for v in combo) for combo in combinations(vals,size) if condition(combo)),default=None)
    if elm:
        return {'ELMAB3':best(5,lambda a:any(v[1]=='english' for v in a) and any(v[2] in ('math','mathematics','e-math','elementary mathematics') for v in a))}
    def l1r(a):
        for l in a:
            if l[1]!='english' and not l[2].startswith('higher '): continue
            rest=[v for v in a if v is not l]
            if any(v[1]=='humanities' for v in rest) and any(v[1] in ('math','science') for v in rest) and sum(v[1] in ('humanities','math','science') for v in rest)>=3: return True
        return False
    result={'L1R4':best(5,l1r),'L1R5':best(6,l1r)}
    selected={str(x).lower() for x in (r2 or [])}
    result['ELR2B2']=best(5,lambda a:any(v[1]=='english' for v in a) and selected.issubset({v[2] for v in a if v[1]!='english'})) if len(selected)==2 else None
    return result


def recommend_study(subjects, stream='G3', weekly_hours=10, r2=None, aggregate_targets=None):
    """subjects: [{name, level, history: [native grade strings oldest first], target_grade,
    predicted_grade, days_until_exam}]. Only current subjects and same-level history.
    """
    if stream not in ('G2','G3','SBB'): raise ValueError('Invalid stream')
    if not isinstance(weekly_hours,(int,float)) or not isfinite(weekly_hours) or not 0<=weekly_hours<=168: raise ValueError('Invalid weekly hours')
    rows=[]; seen=set()
    for s in subjects:
        name=s['name'].strip(); level=s['level']
        if level not in ('G2','G3') or not name or (name.casefold(),level) in seen: raise ValueError('Invalid or duplicate subject')
        seen.add((name.casefold(),level))
        h=[p for g in s.get('history',[]) if (p:=points(g,level)) is not None]
        target = points(s.get('target_grade'), level)
        if h and target is not None:
            target = min(target, h[-1])
        rows.append(dict(name=name,level=level,history=h,latest=h[-1] if h else None,target=target,forecast=points(s.get('predicted_grade'),level),days=s.get('days_until_exam')))
    current=aggregate(rows,stream,r2) if rows and all(s['latest'] is not None for s in rows) else {}
    opportunities=[]; priorities=[]; risks=[]; health=[]; advice=[]
    for s in rows:
        name,level,h,g,t,f,d=(s[k] for k in ('name','level','history','latest','target','forecast','days'))
        span=5 if level=='G2' else 8
        trend=(h[-1]-h[0])/(len(h)-1) if len(h)>=2 else None
        volatility=pstdev(h) if len(h)>=3 else None
        impacts=[]
        if g is not None:
            for step in (1,2):
                if g-step<1: continue
                changed=[dict(x,latest=g-step) if x is s else x for x in rows]
                after=aggregate(changed,stream,r2) if current else {}
                for k,v in current.items():
                    if v is not None and after.get(k) is not None and v>=after[k]:
                        impacts.append(v-after[k]); opportunities.append(dict(subject=name,level=level,aggregate=k,from_grade=label(g,level),to_grade=label(g-step,level),points_saved=v-after[k]))
        gap=max(0,g-t) if g is not None and t is not None else None
        forecast_gap=max(0,f-t) if f is not None and t is not None else None
        factors=dict(weakness=100-performance(g,level) if g is not None else None,goal_gap=clamp(100*gap/span) if gap is not None else None,decline=clamp(50*trend) if trend is not None else None,aggregate=clamp(50*max(impacts,default=0)) if any(v is not None for v in current.values()) else None,forecast_risk=clamp(100*forecast_gap/span) if forecast_gap is not None else None,volatility=clamp(50*volatility) if volatility is not None else None,urgency=clamp(100*(14-d)/14) if isinstance(d,(int,float)) and d>=0 else None)
        p=weighted(factors,PRIORITY_WEIGHTS) if g is not None else None
        priority='Insufficient data' if p is None else 'High' if p>=65 else 'Moderate' if p>=35 else 'Low'
        priorities.append(dict(subject=name,level=level,score=round(p,2) if p is not None else None,priority=priority,factors=factors,history_count=len(h),latest_grade=label(g,level) if g else None,target_grade=label(t,level) if t else None,predicted_grade=label(f,level) if f else None))
        if g is not None:
            health.append(dict(performance=performance(g,level),trend=clamp(50-25*trend) if trend is not None else None,goals=100-100*gap/span if gap is not None else None,consistency=100-clamp(50*volatility) if volatility is not None else None,forecast=performance(f,level) if f is not None else None))
        actions=list(STRATEGIES[category(name)])
        def risk(kind,severity,reason,action): risks.append(dict(subject=name,level=level,type=kind,severity=severity,reason=reason,action=action))
        if len(h)<2: risk('Insufficient history','Info','Fewer than two valid results.','Record more examinations.'); actions.append('Establish a regular revision routine.')
        if trend is not None and trend>0: risk('Declining performance','High' if trend>=1 else 'Moderate','Grades have worsened over the recorded period.','Review previous mistakes.'); actions.append('Review recent mistakes and rebuild understanding.')
        elif trend is not None and trend<0: actions.append('Continue effective revision habits.')
        if volatility is not None and volatility>=1.5: risk('Grade volatility','Moderate','Recorded grades fluctuate substantially.','Use consistent practice and review exam technique.')
        if forecast_gap: risk('Forecast goal gap','High' if forecast_gap>=2 else 'Moderate','Experimental forecast is worse than the target.','Increase targeted practice.'); actions.append('Schedule extra practice towards your target.')
        if isinstance(d,(int,float)) and 0<=d<=7 and p is not None and p>=35: risk('Exam urgency','Moderate','A priority subject has an exam within seven days.','Prepare a short revision checklist.')
        advice.append(dict(subject=name,level=level,actions=actions))
    factors={k:mean(v[k] for v in health if v[k] is not None) if any(v[k] is not None for v in health) else None for k in HEALTH_WEIGHTS}
    score=weighted(factors,HEALTH_WEIGHTS)
    classification='Insufficient data' if score is None else 'Excellent' if score>=85 else 'Good' if score>=70 else 'Developing' if score>=55 else 'Needs Attention' if score>=40 else 'High Support Needed'
    for k,target in (aggregate_targets or {}).items():
        if current.get(k) is not None and current[k]>target: risks.append(dict(subject=None,type='Aggregate target gap',severity='Moderate',reason=f'{k} exceeds the target by {current[k]-target} points.',action='Review aggregate improvement opportunities.'))
    if current.get('ELMAB3') is not None and current['ELMAB3']>12: risks.append(dict(subject=None,type='PFP planning',severity='Moderate',reason='Gross ELMAB3 exceeds the indicative 12-point planning threshold.',action='Review current official pathway requirements.'))
    priorities.sort(key=lambda x: (x['score'] is not None,x['score'] or 0),reverse=True)
    known=[x['score'] for x in priorities if x['score'] is not None]; neutral=mean(known) if known else 1
    weights=[x['score'] if x['score'] is not None else neutral for x in priorities]; total=sum(weights); n=len(weights)
    minutes=round(weekly_hours*60); raw=[minutes*(.3/n+.7*w/total) if total else minutes/n for w in weights] if n else []
    allocated=[int(v) for v in raw]
    for i in sorted(range(n),key=lambda i:raw[i]-allocated[i],reverse=True)[:minutes-sum(allocated)]: allocated[i]+=1
    plan=[dict(subject=x['subject'],level=x['level'],minutes=m,hours=round(m/60,2)) for x,m in zip(priorities,allocated)]
    beneficial = {(op['subject'], op['level'], op['aggregate']) for op in opportunities if op['points_saved'] > 0}
    opportunities = [op for op in opportunities if (op['subject'], op['level'], op['aggregate']) in beneficial]
    combined = {}
    for k, old in current.items():
        if old is None:
            combined[k] = None
            continue
        best = {}
        for op in opportunities:
            if op['aggregate'] == k:
                key = (op['subject'], op['level'])
                grade = points(op['to_grade'], op['level'])
                best[key] = min(best.get(key, grade), grade)
        changed = [dict(s, latest=best.get((s['name'], s['level']), s['latest'])) for s in rows]
        combined[k] = aggregate(changed, stream, r2).get(k)
    return dict(status='success',stream=stream,academic_health=dict(score=round(score,2) if score is not None else None,classification=classification,factors=factors),subject_priorities=priorities,aggregate_optimisation=dict(current=current,combined_improved=combined,opportunities=sorted(opportunities,key=lambda x:x['points_saved'],reverse=True)),study_recommendations=advice,study_action_plan=plan,academic_risks=risks,data_sufficiency=dict(subjects=n,with_results=len(health),with_two_results=sum(len(s['history'])>=2 for s in rows),with_forecast=sum(s['forecast'] is not None for s in rows)))
