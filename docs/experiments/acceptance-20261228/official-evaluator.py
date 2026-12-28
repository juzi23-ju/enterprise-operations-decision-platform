import argparse, datetime, hashlib, json, pathlib, stat, sys, zipfile
import pandas as pd
import numpy as np
import vn2_play, vn2_simulate as official, vn2_benchmark
from operations.vn2_forecast import build_series_index, forecast_from_series
from operations.vn2_policy import PolicyParams, propose_orders
from operations.vn2_simulator import ComboState, SimState, advance, score
ROOT=pathlib.Path(__file__).resolve().parent
PARAMS=PolicyParams("ma13_cov3_sf0", "ma13", 3, 0)
HEAD="a1454cd4b6e146885b9543bfe18f4dfd52dead08"
def key(index): return tuple(map(str,index))
def state_for(frame, week):
    return SimState(week, [ComboState(*key(idx), int(row["End Inventory"]), {week:int(row["In Transit W+1"]), week+1:int(row["In Transit W+2"])}) for idx,row in frame.iterrows()])
def candidate(sales, in_stock, master, state):
    assert sales.index.equals(in_stock.index) and sales.index.equals(state.index)
    assert list(sales.columns)==list(in_stock.columns) and len(sales.columns)>=157
    dates=pd.DatetimeIndex(pd.to_datetime(sales.columns))
    week=int((dates[-1]-official.WEEK_0).days//7)+1
    assert 1<=week<=6 and dates[-1]==pd.Timestamp(official.week_date(week-1))
    assert len(dates)==157+week-1 and dates.is_monotonic_increasing and all((dates[1:]-dates[:-1]).days==7)
    assert np.all(np.isin(in_stock.to_numpy(), [True,False]))
    # Sequential index is absolute history week; no held-out future is passed.
    rows=[(*key(idx), j+1, int(sales.iat[i,j]), bool(in_stock.iat[i,j])) for i,idx in enumerate(sales.index) for j in range(len(dates))]
    series=build_series_index(rows)
    forecast=forecast_from_series(series,len(dates),1,{"method":"ma13"})
    proposal=propose_orders(state_for(state,week),forecast,PARAMS,order_week=week)
    return pd.Series([proposal.orders[key(idx)] for idx in sales.index],index=sales.index,name="Orders")
def parity(orders,states,data):
    current=state_for(states[0],1)
    traces=[]; mismatches=0; compared=0
    for week in range(1,9):
        demand={key(idx):int(q) for idx,q in data["sales"][official.week_date(week)].items()}
        placed={} if week>6 else {key(idx):int(q) for idx,q in orders[week-1].items()}
        current,trace=advance(current,placed,demand)
        ref=states[week]
        ids={key(idx):idx for idx in ref.index}
        for t in trace.combos:
            row=ref.loc[ids[t.key]]
            prev=states[week-1].loc[ids[t.key]]
            flight=dict(t.in_transit_end)
            actual=(t.arrival,t.available,t.fulfilled,t.lost,t.ending,flight.get(week+1,0),flight.get(week+2,0),float(t.holding_cost),float(t.lost_cost))
            expected=(int(prev["In Transit W+1"]),int(row["Start Inventory"]),int(row["Sales"]),int(row["Missed Sales"]),int(row["End Inventory"]),int(row["In Transit W+1"]),int(row["In Transit W+2"]),float(row["Holding Cost"]) if week>=3 else 0,float(row["Shortage Cost"]) if week>=3 else 0)
            mismatches+=sum(abs(a-b)>1e-8 for a,b in zip(actual,expected)); compared+=len(actual)
        traces.append(trace)
    costs=score(traces).to_dict()
    return {"checked_fields":compared,"mismatch_fields":mismatches,"project_cost":costs}
def fixture():
    idx=pd.MultiIndex.from_tuples([("s","p")],names=["Store","Product"])
    history=pd.DataFrame(2,index=idx,columns=[d.strftime("%Y-%m-%d") for d in pd.date_range(end=official.WEEK_0,periods=157,freq="W-MON")])
    flags=pd.DataFrame(True,index=idx,columns=history.columns)
    initial=pd.DataFrame({"End Inventory":[4],"In Transit W+1":[2],"In Transit W+2":[3],"Cumulative Holding Cost":[0.0],"Cumulative Shortage Cost":[0.0]},index=idx)
    assert candidate(history,flags,pd.DataFrame(index=idx),initial).iloc[0]==1
    assert state_for(initial,1).combos[0].in_transit=={1:2,2:3}
    data={"sales":pd.DataFrame({official.week_date(w):[3] for w in range(1,9)},index=idx),"initial":initial}
    orders=[pd.Series([4],index=idx) for _ in range(6)]
    states=official.run(orders,data)
    p=parity(orders,states,data)
    assert p["mismatch_fields"]==0 and p["checked_fields"]==72
    print("synthetic fixture passed",p)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def freeze(archive):
    fixture()
    files=[ROOT/"evaluator.py",ROOT/"frozen.tar", ROOT/"vn2_benchmark.py",ROOT/"vn2_play.py",ROOT/"vn2_simulate.py"]
    m={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"git_head":HEAD,"candidate":PARAMS.to_dict(),"benchmark_target":4334.0,"tolerance":0.1,"protocol":"official play once per fixed policy; score weeks 3-8; candidate observes only organizer round history through week k-1; compare frozen project advance using same order and realized demand, 9 fields per combo/week; no tuning, no historical holdout, no models; raw traces not published","python":sys.version,"pandas":pd.__version__,"numpy":np.__version__,"sha256":{p.name:sha(p) for p in files},"archive_sha256":sha(archive)}
    (ROOT/"freeze.json").open("x",encoding="utf8").write(json.dumps(m,indent=2))
    print("freeze complete",json.dumps(m))
def replay(archive):
    manifest=json.loads((ROOT/"freeze.json").read_text(encoding="utf8"))
    assert all(sha(ROOT/p)==digest for p,digest in manifest["sha256"].items())
    assert sha(archive)==manifest["archive_sha256"]
    attempt=ROOT/"official_replay.started"
    attempt.open("x",encoding="utf8").write(datetime.datetime.now(datetime.timezone.utc).isoformat())
    dest=ROOT/"archive"
    dest.mkdir()
    with zipfile.ZipFile(archive) as z:
        seen=set()
        for member in z.infolist():
            name=member.filename
            path=dest.joinpath(*pathlib.PurePosixPath(name).parts).resolve()
            assert path.is_relative_to(dest.resolve()) and "\\" not in name and ":" not in name and name not in seen and not stat.S_ISLNK(member.external_attr>>16)
            assert pathlib.PurePosixPath(name).parts[0]=="vn2-inventory-competition"
            seen.add(name)
            if not member.is_dir(): 
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(z.read(member))
    base=dest/"vn2-inventory-competition"
    # Byte equality of evaluator source copied earlier versus shipped archive.
    source_match={p:sha(ROOT/p)==sha(base/p) for p in ["vn2_play.py","vn2_simulate.py","vn2_benchmark.py"]}
    assert all(source_match.values()),source_match
    data=official.load(base/"Data")
    assert len(data["sales"])==599
    results={}
    for label,policy in [("benchmark",vn2_benchmark.policy),("candidate",candidate)]:
        orders,states=vn2_play.play(policy,data)
        weekly=official.summarize(states)
        scored=weekly.loc[list(official.SCORED)]
        fill=float(scored["Sales"].sum()/(scored["Sales"].sum()+scored["Lost Sales"].sum()))
        results[label]={"cost_eur":official.score(weekly),"holding_eur":round(float(scored["Holding Cost"].sum()),1),"lost_eur":round(float(scored["Shortage Cost"].sum()),1),"lost_units":int(scored["Lost Sales"].sum()),"fulfilled_units":int(scored["Sales"].sum()),"fill_rate":fill,"parity":parity(orders,states,data)}
        print(label,json.dumps(results[label]),flush=True)
    output={"freeze":manifest,"source_match":source_match,"benchmark_target_met":abs(results["benchmark"]["cost_eur"]-4334.0)<=0.1,"results":results}
    (ROOT/"result.json").open("x",encoding="utf8").write(json.dumps(output,indent=2))
    print("complete",flush=True)
if __name__=="__main__":
    mode,archive=sys.argv[1:]; archive=pathlib.Path(archive)
    {"freeze":freeze,"replay":replay}[mode](archive)

