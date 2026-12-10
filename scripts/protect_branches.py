#!/usr/bin/env python3
"""Verify and, with --apply, create missing main/dev branch protection rules.
Uses documented GraphQL mutation instead of the rejected REST PUT.
Never updates/deletes existing rules, never changes Projects or Issues.
"""
import argparse
import json
import subprocess
from pathlib import Path

OWNER = "GemimaOndele"
NAME = "Reinforcement-Learning-Project"
REPO = OWNER + "/" + NAME
parser = argparse.ArgumentParser()
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()

def gh(*argv, data=None):
    p = subprocess.run(["gh", *argv], input=json.dumps(data) if data is not None else None,
                       capture_output=True, text=True, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or p.stdout.strip())
    return json.loads(p.stdout)

def gql(query, variables):
    result = gh("api", "graphql", "--input", "-", data={"query":query,"variables":variables})
    if result.get("errors"):
        raise RuntimeError(str(result["errors"]))
    return result["data"]

selection = ("id pattern requiresApprovingReviews requiredApprovingReviewCount "
             "dismissesStaleReviews requiresConversationResolution "
             "allowsForcePushes allowsDeletions isAdminEnforced requiresStatusChecks")
def repository():
    query = ("query($owner:String!,$name:String!){repository(owner:$owner,name:$name)"
             "{id viewerPermission branchProtectionRules(first:100){pageInfo{hasNextPage} nodes{"
             + selection + "}}}}")
    r = gql(query, {"owner":OWNER,"name":NAME})["repository"]
    if r["viewerPermission"] != "ADMIN":
        raise RuntimeError("Repository admin permission required.")
    if r["branchProtectionRules"]["pageInfo"]["hasNextPage"]:
        raise RuntimeError("More than 100 rules; inspect manually to avoid duplicates.")
    return r

r = repository()
report = {"repository": REPO, "mode":"apply" if args.apply else "audit", "branches":{}, "errors":[]}
for branch in ("main", "dev"):
    endpoint = f"repos/{REPO}/branches/{branch}"
    entry = {}
    report["branches"][branch] = entry
    try:
        before = gh("api", endpoint)
        entry["protected_before"] = before.get("protected")
        existing = [x for x in repository()["branchProtectionRules"]["nodes"] if x["pattern"] == branch]
        if before.get("protected") or existing:
            print(branch, ": existing protection or rule preserved.", flush=True)
        elif args.apply and before.get("protected") is False:
            inp = {"repositoryId":r["id"],"pattern":branch,
                   "requiresApprovingReviews":True,"requiredApprovingReviewCount":1,
                   "dismissesStaleReviews":True,"requiresConversationResolution":True,
                   "allowsForcePushes":False,"allowsDeletions":False,
                   "isAdminEnforced":False,"requiresStatusChecks":False}
            mutation = ("mutation($input:CreateBranchProtectionRuleInput!){"
                        "createBranchProtectionRule(input:$input){branchProtectionRule{"
                        + selection + "}}}")
            result = gql(mutation, {"input":inp})["createBranchProtectionRule"]["branchProtectionRule"]
            entry["created_rule"] = result
            print(branch, ": rule created", flush=True)
        entry["protected_after"] = gh("api", endpoint).get("protected")
        entry["rules"] = [x for x in repository()["branchProtectionRules"]["nodes"] if x["pattern"] == branch]
        print(branch, ": protected =", entry["protected_after"], flush=True)
        if args.apply and entry["protected_after"] is not True:
            report["errors"].append(branch+": protection not confirmed by REST readback")
    except (RuntimeError, KeyError) as e:
        entry["error"] = str(e)
        report["errors"].append(branch+": "+str(e))
        print(branch, ": error:", e, flush=True)

output = Path("scenefocus-branch-protection-audit.json")
output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("Audit:",output)
print("Errors:",report["errors"])
if report["errors"]:
    raise SystemExit(2)
