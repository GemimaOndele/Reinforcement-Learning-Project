#!/usr/bin/env python3
"""Final administrative pass for SceneFocus AI / Projects #10. Default audit; --apply updates existing configuration and protections."""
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
# Final administrative pass. No issue, field or view creation.
from collections import Counter
p=project()
if not p or not p["viewerCanUpdate"]:
    raise SystemExit("No write access to Projects #10")
items=plan(p)
f=fields(p)
status=f.get("Status") or f.get("Statut")
expected=["Overview","Kanban","Roadmap","Responsables","Sprints","Scientific Tasks","Livrables"]
vs={v["name"]:v for v in p["views"]["nodes"]}
missing=[(n,k) for n,i in items.items() for k in spec if k not in values(i)]
print("Project:",p["url"],flush=True)
print("Issues:",len(items),"Planning:",len(items)*len(spec)-len(missing),"/",len(items)*len(spec),flush=True)
print("Views:",len([v for v in expected if v in vs]),"/ 7",flush=True)
if missing or any(v not in vs for v in expected) or not status:
    raise SystemExit("Incomplete initial configuration; no finalization writes performed.")
print("Native status:",status["name"],"Options:",[o["name"] for o in status["options"]],flush=True)

# Preserve all previously configured metadata; ensure the actual status field
# is visible in each table/board, without guessing its localized name.
visible=[f[k]["id"] for k in ["Title","Assignees"] if k in f]+[status["id"]]+[f[k]["id"] for k in spec]
errors=[]
if args.apply:
    for name in expected:
        if name=="Roadmap":
            continue
        try:
            mutate("updateProjectV2View","UpdateProjectV2ViewInput",{"viewId":vs[name]["id"],"configuration":{"visibleFieldIds":visible}},"projectV2View{id name}")
            print("Visible fields checked:",name,flush=True)
        except RuntimeError as e:
            errors.append(name+": "+str(e))
            print("View needs manual check:",name,str(e),flush=True)

    # RL-01 is in progress, not finished. Do not overwrite any other status.
    current=values(items[1]).get(status["name"],{}).get("name")
    target=next((o for o in status["options"] if o["name"] in ("En cours","In Progress")),None)
    if current in ("À faire","Todo") and target:
        try:
            mutate("updateProjectV2ItemFieldValue","UpdateProjectV2ItemFieldValueInput",{"projectId":p["id"],"itemId":items[1]["id"],"fieldId":status["id"],"value":{"singleSelectOptionId":target["id"]}},"projectV2Item{id}")
            print("RL-01: in progress",flush=True)
        except RuntimeError as e:
            errors.append("RL-01: "+str(e))

# Check actual collaborator permissions with local authenticated account.
users={"Gémima":"GemimaOndele","Aminata":"yayeaminata12","Elias":"eliascre","Omar":"omk181920"}
access={}
for name,login in users.items():
    try:
        access[login]=gh("api",f"repos/{REPO}/collaborators/{login}/permission").get("permission")
    except RuntimeError as e:
        access[login]="unverified"
        errors.append("Access "+login+": "+str(e))
    print("Repository permission:",login,access[login],flush=True)
pending=[]
try:
    inv=gh("api",f"repos/{REPO}/invitations?per_page=100")
    pending=[x.get("invitee",{}).get("login") for x in inv if x.get("invitee")]
    print("Pending repository invitations:",pending,flush=True)
except RuntimeError as e:
    errors.append("Pending invitations: "+str(e))
    print("Pending invitations: not verified",flush=True)
if args.apply:
    for n,i in sorted(items.items()):
        owner=values(i).get("Responsable",{}).get("name")
        login=users.get(owner)
        if login and access[login] in ("admin","write","maintain") and login not in [a["login"] for a in i["content"]["assignees"]["nodes"]]:
            try:
                gh("api","--method","POST",f"repos/{REPO}/issues/{n}/assignees",data={"assignees":[login]})
            except RuntimeError as e:
                errors.append("Assign #"+str(n)+": "+str(e))
            time.sleep(1.05)

# Protect only previously unprotected branches, preserve existing rules.
# Owner bypass retained for recovery and the deadline. CI required checks
# are deliberately not forced until the workflow is present and validated
# for PRs targeting both branches.
protection={}
policy={"required_status_checks":None,"enforce_admins":False,
        "required_pull_request_reviews":{"dismiss_stale_reviews":True,"require_code_owner_reviews":False,"required_approving_review_count":1},
        "restrictions":None,"allow_force_pushes":False,"allow_deletions":False,"required_conversation_resolution":True}
for branch in ("main","dev"):
    endpoint=f"repos/{REPO}/branches/{branch}"
    try:
        before=gh("api",endpoint)
        if args.apply and before.get("protected") is False:
            gh("api","--method","PUT",endpoint+"/protection",data=policy)
        after=gh("api",endpoint)
        protection[branch]={"protected_before":before.get("protected"),"protected_after":after.get("protected")}
        if after.get("protected"):
            try:
                detail=gh("api",endpoint+"/protection")
                protection[branch]["review_count"]=detail.get("required_pull_request_reviews",{}).get("required_approving_review_count")
                protection[branch]["force_pushes"]=detail.get("allow_force_pushes",{}).get("enabled")
                protection[branch]["deletions"]=detail.get("allow_deletions",{}).get("enabled")
                protection[branch]["admin_enforcement"]=detail.get("enforce_admins",{}).get("enabled")
            except RuntimeError as e:
                protection[branch]["details_error"]=str(e)
        print("Branch:",branch,protection[branch],flush=True)
    except RuntimeError as e:
        errors.append(branch+": "+str(e))
        protection[branch]={"error":str(e)}
        print("Branch check failed:",branch,str(e),flush=True)

p=project()
items=plan(p)
f=fields(p)
status=f.get("Status") or f.get("Statut")
rows=[{"number":n,"title":i["content"]["title"],"assignees":[a["login"] for a in i["content"]["assignees"]["nodes"]],"values":{k:v.get("name",v.get("date",v.get("text"))) for k,v in values(i).items()}} for n,i in sorted(items.items())]
report={"mode":"apply" if args.apply else "audit","project":p["url"],"views":p["views"]["nodes"],"fields":list(f),"status_options":[o["name"] for o in status["options"]],"status_counts":dict(Counter(r["values"].get(status["name"],"Unassigned") for r in rows)),"permissions":access,"pending_repository_invitations":pending,"branch_protection":protection,"issues":rows,"errors":errors,"manual_checks":["Kanban: group by Status/Statut","Responsables: group by Responsable","Sprints: group by Sprint","Roadmap: start Date de début; target Échéance","Check Projects-specific permissions in Settings > Manage access","Confirm filters return intended tasks"]}
out=Path("scenefocus-project10-final-audit.json")
out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("Status counts:",report["status_counts"])
print("Actual assignees:",sum(bool(r["assignees"]) for r in rows),"/32")
print("Errors:",errors)
print("Audit:",out)
print("Manual view grouping and roadmap settings are not exposed by the documented public GraphQL configuration API.")
if errors:
    sys.exit(2)
