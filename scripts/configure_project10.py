#!/usr/bin/env python3
"""SceneFocus AI / Projects #10. Run locally with authenticated gh.
No issue or project creation/deletion. Default dry run; --apply enables writes.
Preserves populated planning values and existing statuses; renames default
status options by ID. Creates only missing views; never deletes any.
"""
import argparse, json, subprocess, re, sys, time
from pathlib import Path

OWNER="GemimaOndele"
REPO=OWNER+"/Reinforcement-Learning-Project"
NUM=10
parser=argparse.ArgumentParser()
parser.add_argument("--apply",action="store_true")
args=parser.parse_args()
def gh(*argv, data=None):
    p=subprocess.run(["gh",*argv],input=json.dumps(data,ensure_ascii=False) if data is not None else None,text=True,encoding="utf-8",capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or p.stdout.strip())
    return json.loads(p.stdout) if p.stdout.strip() else {}
def gql(query,variables=None):
    r=gh("api","graphql","--input","-",data={"query":query,"variables":variables or {}})
    if r.get("errors"): raise RuntimeError(str(r["errors"]))
    return r["data"]
def project():
    return gql("""query($owner:String!,$num:Int!){user(login:$owner){projectV2(number:$num){
      id title url viewerCanUpdate
      fields(first:100){nodes{... on ProjectV2FieldCommon{id name dataType}
      ... on ProjectV2SingleSelectField{options{id name color description}}}}
      views(first:100){nodes{id name number layout filter}}
      items(first:100){totalCount pageInfo{hasNextPage} nodes{id content{... on Issue{number title body state repository{nameWithOwner} assignees(first:10){nodes{login}}}}
      fieldValues(first:100){nodes{... on ProjectV2ItemFieldSingleSelectValue{name optionId field{... on ProjectV2FieldCommon{id name}}} ... on ProjectV2ItemFieldDateValue{date field{... on ProjectV2FieldCommon{id name}}} ... on ProjectV2ItemFieldTextValue{text field{... on ProjectV2FieldCommon{id name}}}}}}}
    }}}""",{"owner":OWNER,"num":NUM})["user"]["projectV2"]
def mutate(name,typ,inp,selection):
    # Pace authenticated writes and retry transient throttling only.
    for attempt in range(5):
        time.sleep(1.05)
        try:
            return gql("mutation($input:"+typ+"!){"+name+"(input:$input){"+selection+"}}",{"input":inp})[name]
        except RuntimeError as e:
            if not any(x in str(e).lower() for x in ("rate limit","secondary rate","abuse detection")) or attempt==4:
                raise
            delay=60*(attempt+1)
            print("GitHub rate limit; retry in",delay,"seconds",flush=True)
            time.sleep(delay)
def plan(p):
    items={}
    for i in p["items"]["nodes"]:
        c=i.get("content") or {}
        if c.get("repository",{}).get("nameWithOwner","").lower()!=REPO.lower(): continue
        n=c.get("number")
        if isinstance(n,int) and 1<=n<=32:
            if n in items: raise RuntimeError("Duplicate issue #"+str(n))
            items[n]=i
    if p["items"]["pageInfo"]["hasNextPage"] or set(items)!=set(range(1,33)):
        raise RuntimeError("Expected exactly the 32 original issues in the first page; aborting without changes.")
    return items
def fields(p): return {f["name"]:f for f in p["fields"]["nodes"] if f and "name" in f}
def values(i): return {v["field"]["name"]:v for v in i["fieldValues"]["nodes"] if v and v.get("field") and v.get("field",{}).get("name")}
def option(name,color="GRAY",description=""):
    return {"name":name,"color":color,"description":description}
spec={
 "Priorité":("SINGLE_SELECT",[option("P0","RED"),option("P1","ORANGE"),option("P2","BLUE")]),
 "Sprint":("SINGLE_SELECT",[option("Sprint "+str(n),"BLUE") for n in range(1,5)]),
 "Catégorie":("SINGLE_SELECT",[option(x,"BLUE") for x in ["Recherche","Développement","Test","Documentation","Livrable"]]),
 "Responsable":("SINGLE_SELECT",[option(x,"GREEN") for x in ["Gémima","Aminata","Elias","Omar","Équipe"]]),
 "Date de début":("DATE",[]),"Échéance":("DATE",[])
}
# Scheduled starts and task classifications, not actual completion claims.
starts=[8,8,8,9,12,14,17,20,8,9,9,10,10,13,10,8,9,9,10,10,12,15,12,15,9,15,17,17,18,8,20,22]
types=["Documentation","Recherche","Recherche","Développement","Développement","Test","Test","Livrable","Développement","Recherche","Développement","Développement","Test","Test","Développement","Développement","Développement","Développement","Développement","Test","Développement","Test","Développement","Test","Recherche","Test","Développement","Test","Développement","Documentation","Livrable","Livrable"]
def metadata(n,i):
    b=i["content"].get("body","")
    d=re.search(r"(\d{2})/12/2026",b)
    priority=re.search(r"Priorité\s*:\s*\**\s*(P[012])",b)
    if not d or not priority: raise RuntimeError("Missing due date/priority in issue #"+str(n))
    due=int(d.group(1))
    start=min(starts[n-1],due)
    sprint=1 if due<=12 else 2 if due<=16 else 3 if due<=19 else 4
    owner="Gémima" if n<=8 else "Aminata" if n<=15 else "Elias" if n<=22 else "Omar" if n<=29 else "Équipe"
    return {"Priorité":priority.group(1),"Sprint":"Sprint "+str(sprint),"Catégorie":types[n-1],"Responsable":owner,"Date de début":f"2026-12-{start:02}","Échéance":f"2026-12-{due:02}"}
p=project()
if not p or not p["viewerCanUpdate"]: raise SystemExit("No write access to Projects #10")
items=plan(p)
planned={n:metadata(n,i) for n,i in items.items()}
print("Script v1.1 — Catégorie (Type is reserved)")
print("Project:",p["title"],p["url"],"Issues:",len(items))
print("Existing fields:",", ".join(fields(p)))
print("Existing views:",", ".join(v["name"] for v in p["views"]["nodes"]))
if not args.apply:
    print("Dry run only. Run again with --apply to perform changes.")
    sys.exit(0)
# Reuse native status and preserve IDs when renaming default choices.
f=fields(p)
status=f.get("Status") or f.get("Statut")
if not status or status["dataType"]!="SINGLE_SELECT": raise RuntimeError("Native status field not found")
mapping={"Todo":"À faire","In Progress":"En cours","Done":"Terminé"}
existing=status["options"]
opts=[]
for o in existing:
    target=mapping.get(o["name"],o["name"])
    if target!=o["name"] and any(x["name"]==target for x in existing):
        raise RuntimeError("Conflicting existing status options; review manually")
    opts.append({"id":o["id"],"name":target,"color":o["color"],"description":o.get("description") or ""})
for name,color in [("À valider","PURPLE"),("Bloqué","RED")]:
    if not any(o["name"]==name for o in opts): opts.append(option(name,color))
if status["name"]!="Statut" or opts!=existing:
    mutate("updateProjectV2Field","UpdateProjectV2FieldInput",{"fieldId":status["id"],"name":"Statut","singleSelectOptions":opts},"projectV2Field{... on ProjectV2FieldCommon{id name}}")
p=project()
for name,(typ,opts) in spec.items():
    f=fields(p)
    print("Field:",name,"(reuse)" if name in f else "(create)",flush=True)
    if name in f:
        if f[name]["dataType"]!=typ: raise RuntimeError("Incompatible existing field: "+name)
        if opts:
            old=f[name]["options"]
            missing=[o for o in opts if o["name"] not in {x["name"] for x in old}]
            if missing:
                old=[{"id":x["id"],"name":x["name"],"color":x["color"],"description":x.get("description") or ""} for x in old]
                mutate("updateProjectV2Field","UpdateProjectV2FieldInput",{"fieldId":f[name]["id"],"singleSelectOptions":old+missing},"projectV2Field{... on ProjectV2FieldCommon{id}}")
    else:
        inp={"projectId":p["id"],"dataType":typ,"name":name}
        if opts: inp["singleSelectOptions"]=opts
        mutate("createProjectV2Field","CreateProjectV2FieldInput",inp,"projectV2Field{... on ProjectV2FieldCommon{id name}}")
    p=project()
f=fields(p); items=plan(p)
for n,i in sorted(items.items()):
    current=values(i)
    for name,val in planned[n].items():
        if name in current: continue
        field=f[name]
        value={"date":val} if field["dataType"]=="DATE" else {"singleSelectOptionId":next(o["id"] for o in field["options"] if o["name"]==val)}
        mutate("updateProjectV2ItemFieldValue","UpdateProjectV2ItemFieldValueInput",{"projectId":p["id"],"itemId":i["id"],"fieldId":field["id"],"value":value},"projectV2Item{id}")
    print("Planning checked:",n)
# Assign only verified users with write access, preserve all existing assignees.
users={"Gémima":"GemimaOndele","Aminata":"yayeaminata12","Elias":"eliascre","Omar":"omk181920"}
access={}
for name,login in users.items():
    try: access[login]=gh("api",f"repos/{REPO}/collaborators/{login}/permission").get("permission")
    except RuntimeError as e: access[login]="unverified"; print("Permission check:",login,str(e))
for n,i in sorted(items.items()):
    login=users.get(planned[n]["Responsable"])
    if login and access[login] in ("admin","write","maintain") and login not in [a["login"] for a in i["content"]["assignees"]["nodes"]]:
        try: gh("api","--method","POST",f"repos/{REPO}/issues/{n}/assignees",data={"assignees":[login]})
        except RuntimeError as e: print("Assignment not confirmed:",n,str(e))
# GraphQL supports view creation/name/layout/filter/visible fields.
# Grouping and roadmap date bindings on existing views may need UI adjustments.
views=[("Kanban","BOARD_LAYOUT",""),("Overview","TABLE_LAYOUT",""),("Roadmap","ROADMAP_LAYOUT",""),("Responsables","BOARD_LAYOUT",""),("Sprints","BOARD_LAYOUT",""),("Scientific Tasks","TABLE_LAYOUT",'catégorie:Recherche,Développement,Test'),("Livrables","TABLE_LAYOUT",'catégorie:Documentation,Livrable')]
p=project(); f=fields(p)
visible=[f[x]["id"] for x in ["Title","Statut","Responsable","Priorité","Sprint","Catégorie","Date de début","Échéance"] if x in f]
for name,layout,flt in views:
    vs={v["name"]:v for v in project()["views"]["nodes"]}
    existing=vs.get(name)
    if name=="Kanban" and not existing: existing=vs.get("View 1")
    if existing: view_id=existing["id"]
    else:
        inp={"projectId":p["id"],"name":name,"layout":layout}
        view_id=mutate("createProjectV2View","CreateProjectV2ViewInput",inp,"projectV2View{id}")["projectV2View"]["id"]
    inp={"viewId":view_id,"name":name,"layout":layout,"filter":flt}
    if layout!="ROADMAP_LAYOUT": inp["configuration"]={"visibleFieldIds":visible}
    try:
        mutate("updateProjectV2View","UpdateProjectV2ViewInput",inp,"projectV2View{id name number layout filter}")
    except RuntimeError as e:
        if "configuration" not in inp: raise
        print("View configuration rejected; retry without visible fields:",name,str(e),flush=True)
        inp.pop("configuration")
        mutate("updateProjectV2View","UpdateProjectV2ViewInput",inp,"projectV2View{id name number layout filter}")
    print("View checked:",name,flush=True)
# Read-only verification of branch protections; never change repo rules here.
protection={}
for branch in ["main","dev"]:
    try:
        x=gh("api",f"repos/{REPO}/branches/{branch}")
        protection[branch]={"protected":x.get("protected")}
        try: protection[branch]["details"]=gh("api",f"repos/{REPO}/branches/{branch}/protection")
        except RuntimeError as e: protection[branch]["details_error"]=str(e)
    except RuntimeError as e: protection[branch]={"error":str(e)}
p=project(); items=plan(p)
report={"project":p["url"],"views":p["views"]["nodes"],"fields":list(fields(p)),"permissions":access,"branch_protection":protection,"issues":[{"number":n,"assignees":[a["login"] for a in i["content"]["assignees"]["nodes"]],"values":{k:v.get("name",v.get("date",v.get("text"))) for k,v in values(i).items()}} for n,i in sorted(items.items())],"manual_checks":["Group Kanban by Statut, Responsables by Responsable, Sprints by Sprint; set roadmap start and target date fields.","Verify native status workflows and project-specific collaborator permissions in Settings."]}
Path("scenefocus-project10-verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
missing=[(n,name) for n,i in sorted(items.items()) for name in spec if name not in values(i)]
missing_views=[name for name,_,_ in views if name not in {v["name"] for v in p["views"]["nodes"]}]
print("Verified issues:",len(items))
print("Planning values present:",len(items)*len(spec)-len(missing),"/",len(items)*len(spec))
print("Missing values:",missing)
print("Missing views:",missing_views)
print("Verification report: scenefocus-project10-verification.json")
if missing or missing_views: sys.exit(2)
