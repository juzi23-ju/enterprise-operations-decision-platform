"""Independent offline historical evaluation; production guard untouched."""
import csv, hashlib, json, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
from operations.vn2_backtest import BacktestWindow, backtest
from operations.vn2_etl import _parse_fact
from operations.vn2_forecast import build_series_index, forecast_from_series
from operations.vn2_policy import PolicyParams, propose_orders
from operations.vn2_simulator import ComboState, OrderProposal, SimState, SimulatorConfig, advance, score

ROOT = Path(__file__).resolve().parent
DATA = Path(__import__("os").environ["VN2_EVALUATOR_DATA_DIR"])
NAMES = ("ma13_cov3_sf0", "official_seasonal_cov4_sf0", "naive_ma8_cov3_sf0")
STARTS = (134,142,150)
SCENARIOS = ("base","oos_uplift")
CONFIG = SimulatorConfig()
def sha(p):
    return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
def write(p,obj):
    with p.open("x",encoding="utf-8") as f: json.dump(obj,f,ensure_ascii=False,indent=2)
def params():
    obj=json.loads((ROOT/"evaluation/vn2-candidates.json").read_text())
    by_id={r["candidate_id"]:r for r in obj["candidates"]}
    selected=[]
    for name in NAMES:
        r=by_id[name]; selected.append(PolicyParams(name,r["method"],r["coverage_weeks"],r["safety_factor"]))
    assert [p.to_dict() for p in selected]==[
        dict(candidate_id=NAMES[0], method="ma13",coverage_weeks=3.0,safety_factor=0.0),
        dict(candidate_id=NAMES[1],method="official_seasonal",coverage_weeks=4.0,safety_factor=0.0),
        dict(candidate_id=NAMES[2],method="naive_ma8",coverage_weeks=3.0,safety_factor=0.0)]
    return selected
def forecast_only(rows, as_of, policy):
    visible=[r for r in rows if r[2]<=as_of]
    assert all(r[2]<=as_of for r in visible)
    return forecast_from_series(build_series_index(visible),as_of,1,{"method":policy.method})
def evaluate(rows,combos,start,p,scenario):
    row_map={(s,i,w):(q,stock) for s,i,w,q,stock in rows}
    on_hand={}; uplift={}
    for s,i in combos:
        all_values=[]; stocked=[]
        for w in range(start-13,start):
            q,in_stock=row_map[s,i,w]; all_values.append(q)
            if in_stock: stocked.append(q)
        vals=stocked or all_values
        on_hand[s,i]=(2*sum(vals)+len(vals)-1)//len(vals) if vals else 0
        uplift[s,i]=round(statistics.median(stocked)) if stocked else None
    state=SimState(week=1,combos=tuple(ComboState(s,i,on_hand[s,i],{}) for s,i in combos),version=0)
    traces=[]; orders_total=0; abs_error=0.; demand_total=0; obs=0
    for t in range(1,9):
        forecast=forecast_only(rows,start+t-2,p)
        proposal=propose_orders(state,forecast,p,order_week=t) if CONFIG.is_order_week(t) else OrderProposal(week=t,orders={key:0 for key in combos})
        orders_total+=proposal.total_units
        demands={}
        for s,i in combos:
            q,stock=row_map[s,i,start+t-1]
            floor=uplift[s,i]
            demands[s,i]=max(q,floor) if scenario=="oos_uplift" and not stock and floor is not None else q
        state,trace=advance(state,proposal,demands,CONFIG)
        if trace.scored:
            for combo in trace.combos:
                abs_error+=abs(forecast[combo.key].weekly_forecast-combo.demand)
                demand_total+=combo.demand; obs+=1
        traces.append(trace)
    cost=score(traces,CONFIG)
    return dict(start_week=start,total_cost=round(float(cost.holding+cost.lost),4),holding_cost=round(float(cost.holding),4),
        lost_cost=round(float(cost.lost),4),fill_rate=None if cost.fill_rate is None else float(cost.fill_rate),
        lost_units=cost.lost_units,ending_units=cost.ending_units,scored_weeks=list(cost.scored_weeks),
        wape=None if not demand_total else abs_error/demand_total,mae=None if not obs else abs_error/obs,
        orders_total=orders_total,initial_on_hand_total=sum(on_hand.values()),demand_total=demand_total)
def selftest():
    combos=(("s1","p1"),("s2","p2"))
    rows=[(s,i,w,(w*3+j)%11, (w+j)%7!=0) for j,(s,i) in enumerate(combos) for w in range(1,110)]
    row_dicts=[dict(store_id=s,product_id=i,week_idx=w,sales_qty=q,in_stock=stock) for s,i,w,q,stock in rows]
    checks=0
    for p in params():
        for scenario in SCENARIOS:
            a=evaluate(rows,combos,62,p,scenario)
            b=backtest(p,[BacktestWindow("dev_w062",62,"development")],scenario,CONFIG,history_rows=row_dicts,combos=combos)["windows"][0]
            for key in a: assert a[key]==b[key], (key,a[key],b[key])
            altered=[(s,i,w,q+999999 if w>61 else q,not stock if w>61 else stock) for s,i,w,q,stock in rows]
            assert forecast_only(rows,61,p)==forecast_only(altered,61,p)
            checks+=1
    try: BacktestWindow("holdout_w134",134,"holdout")
    except ValueError: pass
    else: raise AssertionError("production guard unexpectedly accepts holdout")
    parsed,dates,_ = _parse_fact(["store_id","product_id","week_date","units_sold","in_stock"], [["s","p","2024-01-08","2.0","1"],["s","p","2024-01-01","3","false"]])
    assert [(r["week_idx"],r["sales_qty"],r["in_stock"]) for r in parsed] == [(1,3,"false"),(2,2,"true")]
    print("source-schema synthetic mapping check: PASS")
    print(f"synthetic exact P3 parity: {checks}/6; future perturbation unchanged: {checks}/6; production holdout guard intact")
def freeze():
    assert (ROOT/"verification.log").exists()
    assert "6/6" in (ROOT/"verification.log").read_text()
    paths=["evaluator.py","source.tar","evaluation/vn2-candidates.json","evaluation/vn2-split.json","docs/vn2-baselines.json","operations/vn2_etl.py","operations/vn2_backtest.py","operations/vn2_forecast.py","operations/vn2_policy.py","operations/vn2_simulator.py","verification.log"]
    manifest=dict(attempt1_freeze_sha256=sha(ROOT/"attempt1-freeze_manifest.json"),attempt1_evaluator_sha256=sha(ROOT/"attempt1-evaluator.py"),attempt1_run_log_sha256=sha(ROOT/"attempt1-run.log"),frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_head="a1454cd4b6e146885b9543bfe18f4dfd52dead08",
        remote_main="fd3e66ff6b7f62614cdaafc43d216dd702ff2549",file_sha256={name:sha(ROOT/name) for name in paths},
        data_sha256={name:sha(DATA/name) for name in ("fact_weekly_sales.csv","dim_combo.csv")},
        candidate_order=[p.to_dict() for p in params()],starts=STARTS,scenarios=SCENARIOS,config=CONFIG.to_dict(),
        policy="one completed evaluation; attempt 1 failed in schema load before candidate evaluation; administrative adapter uses frozen P1 ETL; no tuning; aggregate-only; no sealed replay; historical reserved evaluation not absolutely blind")
    write(ROOT/"freeze_manifest.json",manifest)
    print("frozen manifest saved prior to parsing historical records")
def load():
    with (DATA/"dim_combo.csv").open(encoding="utf-8",newline="") as f:
        combos=tuple(sorted((r["store_id"].strip(),r["product_id"].strip()) for r in csv.DictReader(f)))
    assert len(combos)==len(set(combos))==599
    with (DATA/"fact_weekly_sales.csv").open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f)
        header=next(reader)
        parsed, week_date_map, mapping_info=_parse_fact(header,list(reader))
    assert week_date_map["rule"]=="sorted_unique_week_date_1_based"
    assert len(week_date_map["weeks"])==157
    rows=[(r["store_id"],r["product_id"],r["week_idx"],r["sales_qty"],r["in_stock"]=="true") for r in parsed]
    keys={(s,i,w) for s,i,w,_,_ in rows}
    assert len(rows)==len(keys)==94043 and keys=={(s,i,w) for s,i in combos for w in range(1,158)}
    return sorted(rows),combos
def run():
    m=json.loads((ROOT/"freeze_manifest.json").read_text())
    for name,digest in m["file_sha256"].items(): assert sha(ROOT/name)==digest
    for name,digest in m["data_sha256"].items(): assert sha(DATA/name)==digest
    write(ROOT/"run_started.json",{"started_utc":datetime.now(timezone.utc).isoformat(),"freeze_sha256":sha(ROOT/"freeze_manifest.json")})
    rows,combos=load()
    out={"freeze_sha256":sha(ROOT/"freeze_manifest.json"),"scenarios":{}}
    for scenario in SCENARIOS:
        scenario_report={}
        for p in params():
            windows=[evaluate(rows,combos,start,p,scenario) for start in STARTS]
            scenario_report[p.candidate_id]={"windows":windows,"mean":{k:statistics.mean(w[k] for w in windows) for k in ("total_cost","fill_rate","lost_units","holding_cost","lost_cost")}}
        primary=scenario_report[NAMES[0]]["mean"]
        comparisons={}
        for name in NAMES[1:]:
            b=scenario_report[name]["mean"]
            comparisons[name]={"cost_reduction_percent":100*(b["total_cost"]-primary["total_cost"])/b["total_cost"],"fill_rate_difference_percentage_points":100*(primary["fill_rate"]-b["fill_rate"]),"mean_lost_units_difference":primary["lost_units"]-b["lost_units"]}
        out["scenarios"][scenario]={"candidates":scenario_report,"frozen_vs_comparators":comparisons}
    out["completed_utc"]=datetime.now(timezone.utc).isoformat()
    write(ROOT/"holdout_aggregate.json",out)
    print(json.dumps(out,ensure_ascii=False))
if __name__=="__main__":
    {"selftest":selftest,"freeze":freeze,"run":run}[sys.argv[1]]()

