# Future Enterprise Chatbot Authorization Model

## Purpose

The ERP chatbot must enforce the same business-data restrictions as the ERP
application. A user who can ask a natural-language question must not gain access
to records, totals, sensitive fields, exports, files, screens, or chat history
that the user could not access through an authorized ERP workflow.

The permission system stores reusable policies for business resources, actions,
data granularity, and organizational scope. It must not store individual
questions or question-specific rules.

The LLM may help interpret a request, but it is never an authorization
authority. All final decisions are deterministic and fail closed.

## Core Principles

1. Authentication and authorization are separate.
2. Identity comes only from a verified server-side session or signed token.
3. `tblMenuRights` continues to control ERP screen access and navigation.
4. Chatbot data access is controlled by business-resource policies.
5. Resource, action, data granularity, and scope are separate dimensions.
6. RBAC grants candidate permissions; ABAC narrows them using trusted
   organizational attributes.
7. The final SQL structure is authorized, not only the natural-language
   question.
8. Company and row filters are applied before aggregates are calculated.
9. Sensitive columns, exports, attachments, and history are independently
   protected.
10. Missing, conflicting, or unresolved authorization data results in denial.
11. Authorization is enforced outside the LLM.
12. Every sensitive operation is audited without storing confidential results.

## Security Layers

The solution uses four related security layers:

### 1. Authentication

Determines who the user is.

Examples:

- Server-side ERP session
- Signed JWT
- SSO identity

### 2. Screen Authorization

Determines whether the user may open or navigate to an ERP form.

The existing `tblMenuRights` structure remains the source for:

- Form access
- Menu access
- Screen navigation links

Screen authorization does not replace data authorization. A reporting question
may cover several screens, while two users with access to the same screen may
still require different row and column restrictions.

### 3. Data Authorization

Determines which business resources and operations the user may access.

Examples:

- `SALES`
- `SALES_ANALYTICS`
- `PROFITABILITY`
- `PURCHASE`
- `INVENTORY`
- `CUSTOMER`
- `RECEIVABLES`

### 4. Data Enforcement

Determines which rows, columns, aggregates, files, and historical results are
actually returned.

Examples:

- Company isolation
- Own, team, branch, or company scope
- Summary versus detail access
- Sensitive-column removal or masking
- Export and attachment restrictions

## Target Architecture

```text
User
  |
  v
Authenticated ERP Session / JWT / SSO
  |
  v
Verified Identity Context
  UserID, CompanyID, EmployeeID, SalesmanID,
  BranchID, DepartmentID, Roles, Groups
  |
  v
Question Interpretation and Preliminary Resource Detection
  |
  v
Initial Authorization Check
  |
  v
NL2SQL Planning and SQL Generation
  |
  v
SQL AST Inspection
  - Actual tables and views
  - Actual columns
  - Requested operations
  - Aggregate and export behavior
  |
  v
Final Authorization Check
  - RBAC grants
  - ABAC conditions
  - Explicit denies
  - Data granularity
  - Effective scope
  - Sensitive fields
  |
  v
Mandatory Security Enforcement
  - Authorized views or SQL Server RLS
  - AST-based row predicates
  - Parameter binding
  - Column projection or masking
  |
  v
Final SQL Validation
  |
  v
Database Execution
  |
  v
Authorized Formatting / Export / History
  |
  v
Audit Log
```

## Critical Current Identity Gap

The target design requires identity from a verified server-side source.

The current chatbot frontend sends a username from browser `localStorage`, and
the `/chat` endpoint accepts that username in the request body. Browser storage
and request-body identity are user-controlled and must not be trusted for data
authorization.

Before row-level permissions are enabled:

1. Authenticate the chatbot request using the existing ERP session, a signed
   token, or SSO.
2. Derive `UserID`, `CompanyID`, roles, groups, and organizational attributes on
   the server.
3. Ignore or remove user identity supplied in the chat payload.
4. Bind conversations, history, downloads, feedback, and screen navigation to
   the authenticated identity.
5. Reject requests when the authenticated ERP identity cannot be resolved.

This is the first implementation requirement. A complete policy table cannot
protect the system if the caller can choose another username.

## Identity Context

The authorization service builds an immutable identity context for each request:

```text
UserID
CompanyID
EmployeeID
SalesmanID
BranchID
DepartmentID
RoleIDs
GroupIDs
TeamIDs
AuthenticationMethod
SessionID
```

Only trusted server-side data may populate this context. Values mentioned in the
question, such as another salesperson name, are request targets and never become
the authenticated identity.

For connection pooling, database session context must be set and cleared safely
for every checked-out connection. Identity from one pooled connection must never
leak into another request.

## Resource Authorization

Permissions protect stable business resources rather than natural-language
phrases.

| Resource code | Protected information |
|---|---|
| `SALES` | Sales invoices, orders, returns, quantities, and totals |
| `SALES_ANALYTICS` | Sales KPIs, rankings, trends, and comparisons |
| `PROFITABILITY` | Cost, margin, gross profit, and profitability |
| `CUSTOMER` | Customer master data and customer-related details |
| `RECEIVABLES` | Outstanding balances, collections, and aging |
| `INVENTORY` | Stock quantities, movements, and valuation |
| `PURCHASE` | Purchases, supplier transactions, and purchasing analytics |

Examples:

```text
"What did Salesman B sell?"
    -> SALES / READ / DETAIL

"Show total sales by salesperson."
    -> SALES_ANALYTICS / READ / SUMMARY

"Show sales and gross profit by salesperson."
    -> SALES_ANALYTICS / READ / SUMMARY
    -> PROFITABILITY / READ / SUMMARY
```

All required resources must be authorized. Partial answers are allowed only when
the response clearly omits denied resources and cannot reveal them indirectly.
Otherwise, the complete request is denied.

## Resource Catalog

Question classification alone is not sufficient. Create a controlled catalog
that maps resources to the database objects they protect.

The catalog should define:

```text
ResourceCode
SchemaName
ObjectName
ObjectType
AllowedForNL2SQL
CompanyIsolationMode
CompanyColumn or trusted company join path
OwnershipColumn or trusted ownership join path
BranchColumn or trusted branch join path
DepartmentColumn or trusted department join path
SensitiveColumnClassification
RequiredScreenCode, when screen entitlement is a business precondition
IsActive
```

This catalog allows the final SQL AST to be mapped back to authoritative
resources. It also avoids hardcoded question phrases and regex-based permission
rules.

## Actions

Actions are independent permissions:

| Action | Meaning |
|---|---|
| `READ` | Read an authorized resource |
| `EXPORT` | Export authorized results |
| `PRINT` | Generate a printable result |
| `SHARE` | Share a result with another user |
| `VIEW_SENSITIVE` | View fields classified as sensitive |
| `DOWNLOAD_ATTACHMENT` | Download a protected attachment |

Do not combine actions into Boolean columns such as `CanExport` and
`CanViewSensitive` if actions are stored as policy rows. Maintaining both models
would create conflicting sources of truth.

## Data Granularity

Read access requires a separate maximum data granularity:

| Data grain | Meaning |
|---|---|
| `NONE` | No access |
| `SUMMARY` | Authorized totals, counts, KPIs, and grouped results |
| `DETAIL` | Authorized transaction-level records and summary results |

Examples:

- A salesperson may have `DETAIL` access for their own invoices.
- A manager may have `SUMMARY` profitability access for their team.
- An auditor may have `DETAIL` access but no `EXPORT` permission.

`VIEW_SENSITIVE` remains a separate action. Detail access does not automatically
grant access to cost, margin, salary, bank, or personally identifiable fields.

## Data Scopes

| Scope | Meaning |
|---|---|
| `OWN` | Records owned by the authenticated user, employee, or salesperson |
| `TEAM` | Records owned by members of an authorized team |
| `BRANCH` | Records belonging to an authorized branch |
| `DEPARTMENT` | Records belonging to an authorized department |
| `COMPANY` | All permitted records in the authenticated company |

Never store comma-separated or JSON lists of user, team, salesperson, branch, or
department IDs in a policy row. Use normalized membership and scope-binding
tables.

## RBAC and ABAC

Enterprise authorization combines role-based and attribute-based controls.

### RBAC

RBAC establishes candidate permissions through:

- Users
- Groups
- Roles
- Resource/action grants

### ABAC

ABAC narrows candidate permissions using trusted attributes:

- Company
- Branch
- Department
- Team
- Salesperson
- Employee
- Effective dates
- Active status

The effective decision is:

```text
RBAC grants a candidate resource/action permission
AND
all applicable ABAC conditions are satisfied
AND
no matching explicit deny exists
```

## Deterministic Policy Combination

Use explicit, documented policy-combination rules:

1. Ignore inactive or expired policies.
2. Enforce the authenticated company boundary first.
3. Collect policies for the user's roles, groups, and direct assignments.
4. A matching explicit `DENY` overrides matching `ALLOW` grants.
5. Valid allow scopes are additive after denies are applied.
6. Data granularity cannot exceed the highest authorized grain for the effective
   scope.
7. Sensitive fields require a separate matching permission.
8. Missing resource, action, scope, ownership, or identity data means denial.
9. Policy evaluation must produce a reason code and policy version.

Avoid relying only on numeric priority. Explicit allow/deny and deterministic
combination rules are easier to audit and test.

## Recommended Policy Structure

The final table names and datatypes must align with the existing ERP schema.
Conceptually, use normalized structures such as:

### Resource definitions

```text
tblChatbotResources
    ResourceCode
    ResourceName
    IsActive
```

### Resource-to-database mapping

```text
tblChatbotResourceObjects
    ResourceObjectID
    ResourceCode
    SchemaName
    ObjectName
    ObjectType
    CompanyIsolationMode
    CompanyColumnOrPath
    OwnershipColumnOrPath
    IsActive
```

### Policies

```text
tblChatbotPolicies
    PolicyID
    CompanyID
    PrincipalType       -- ROLE, GROUP, or USER
    PrincipalID
    ResourceCode
    ActionCode
    Effect              -- ALLOW or DENY
    DataGrain           -- NONE, SUMMARY, DETAIL; relevant to READ
    ScopeType           -- OWN, TEAM, BRANCH, DEPARTMENT, COMPANY
    EffectiveFrom
    EffectiveTo
    IsActive
    CreatedBy
    CreatedDate
    ModifiedBy
    ModifiedDate
```

### Scope bindings and memberships

```text
tblTeams
tblTeamMembers
tblUserRoles
tblUserGroups
tblUserBusinessIdentity
tblPolicyScopeBindings
```

`tblPolicyScopeBindings` associates a policy with one or more normalized team,
branch, or department records. It must not contain comma-separated IDs.

### Sensitive-field catalog

```text
tblChatbotSensitiveFields
    SensitiveFieldID
    ResourceCode
    SchemaName
    ObjectName
    ColumnName
    Classification
    RequiredAction
    MaskingStrategy
    IsActive
```

Direct user policies should be exceptions. Normal administration should grant
permissions through roles and groups.

## Ownership Metadata

Protected records require an authoritative path to:

```text
Company
Branch
Department
Team
Salesperson or Employee
Record creator, where relevant
```

These values do not need to be physically duplicated in every table if they can
be derived through a trusted, documented join. The resource catalog must define
the approved ownership path.

Without a reliable ownership column or trusted ownership join, the resource
cannot safely support `OWN`, `TEAM`, `BRANCH`, or `DEPARTMENT` access and must be
denied until the model is corrected.

## Screen Authorization

Continue using `tblMenuRights` for form access and navigation.

For the chatbot screen-link feature:

1. The backend returns only a stable screen name or screen code.
2. The ERP resolves it against the authenticated user's permitted menu list.
3. Missing, duplicate, inactive, or unauthorized menu matches produce no link.
4. The route is not invented by the LLM.

For data questions, `tblMenuRights` is defense in depth, not a replacement for
resource authorization. If the business requires a screen permission before a
resource can be queried, define that relationship in the resource catalog
instead of scattering conditions through Python.

## Two-Stage Resource Authorization

### Stage 1: Before SQL generation

Use the interpreted request to identify likely:

- Resources
- Actions
- Requested data grain
- Requested salesperson, team, branch, or company scope
- Export or attachment intent

This stage can reject clearly unauthorized requests early and prevent unnecessary
LLM and database work.

The LLM may contribute semantic evidence at this stage, but its output is not a
security decision.

### Stage 2: After SQL generation

Parse the generated SQL into an AST and derive:

- Every referenced table and view
- Every selected, filtered, joined, grouped, and ordered column
- Aggregate functions
- Subqueries and CTEs
- Cross-database references
- Requested output grain

Map the actual SQL objects to the resource catalog and authorize them again. The
SQL must not execute if it accesses an undeclared resource, unauthorized column,
unsupported ownership path, or broader scope than the approved request.

## Mandatory SQL Enforcement

Do not enforce authorization by performing unrestricted string replacement on
LLM-generated SQL.

Use one or more of:

1. SQL Server Row-Level Security.
2. Authorized reporting views.
3. Stored procedures for high-risk workflows.
4. SQL AST transformation using the existing SQL parser.

Example generated query:

```sql
SELECT
    InvoiceNo,
    CustomerName,
    NetTotal
FROM V_InvoiceHeader;
```

Authorized salesperson scope:

```sql
SELECT
    InvoiceNo,
    CustomerName,
    NetTotal
FROM V_InvoiceHeader
WHERE CompanyID = ?
  AND SalesmanID = ?;
```

The company and salesperson values are bound parameters from the verified
identity context. The LLM never supplies them.

After security predicates are applied:

1. Serialize the transformed AST.
2. Parse it again.
3. Re-run schema, read-only, semantic, and authorization validation.
4. Bind parameters separately.
5. Execute only the final authorized statement.

Prefer one authorized statement per request. If multiple result statements are
supported, each statement must be independently authorized and filtered.

## SQL Server Row-Level Security

Where practical, use SQL Server Row-Level Security as an additional enforcement
layer because database-tier policies apply regardless of which application path
submits a query.

For a middle-tier application using shared database credentials:

1. Set trusted user and company values in `SESSION_CONTEXT`.
2. Use security predicates that read those trusted values.
3. Set or reset context on every pooled connection checkout.
4. Clear context before returning a connection to the pool.
5. Prevent application users from setting arbitrary security context.

Application authorization, AST validation, and database RLS should be
defense-in-depth controls rather than alternatives.

## Multi-Company Isolation

### Shared database

When multiple companies share a database, every protected query must enforce the
authenticated company boundary before any other scope.

### Database per company

When each company has a separate database, isolation must enforce:

- Server-selected database or catalog
- Tenant-bound connection pools
- No user-controlled database name
- No cross-database query unless explicitly authorized
- Verified mapping from authenticated company to database

Do not add a `CompanyID` predicate to tables that do not have one. Use the
isolation strategy recorded in the resource catalog.

## Aggregate Security

Apply row security before:

- `SUM`
- `COUNT`
- `AVG`
- `MIN` and `MAX`
- Rankings
- Top-N queries
- Charts
- KPIs
- Comparisons

Filtering rows before aggregation is necessary but does not eliminate inference
risk. Also consider:

- Minimum group-size thresholds
- Suppression of very narrow groups
- Limits on repeated difference queries
- Rate limits
- Restrictions on combinations of sensitive dimensions
- Audit alerts for repeated probing

Example: a user must not derive another salesperson's confidential amount by
subtracting an authorized own-sales total from a company total.

## Column-Level Security

Classify sensitive columns, for example:

```text
PUBLIC
INTERNAL
CONFIDENTIAL
RESTRICTED
```

Examples of protected fields:

- Cost
- Margin
- Gross profit
- Salary or commission
- Bank details
- Contact information
- Personal identifiers

Enforcement options include:

- Authorized views that omit restricted columns
- Explicit column projection
- SQL Server column permissions
- Dynamic Data Masking as an additional control
- Application masking after authoritative field-level authorization

Dynamic masking must not be the only protection for users capable of issuing
ad-hoc predicates, because sensitive values may be inferred through repeated
queries.

Avoid `SELECT *` for protected resources. The authorized output columns should
be explicitly projected.

## Export, Print, Share, and Attachment Controls

Check these actions independently from `READ`.

A user may have:

```text
SALES / READ / DETAIL / OWN       -> ALLOW
SALES / EXPORT / OWN              -> DENY
SALES / DOWNLOAD_ATTACHMENT / OWN -> DENY
```

Secure generated files with:

- Authenticated download requests
- User and company ownership
- Resource and scope metadata
- Short expiration
- Opaque identifiers
- Revocation or one-time use where required
- No predictable public filenames
- Audit records

The current download endpoint must eventually verify authentication, file
ownership, and `EXPORT` permission rather than relying only on path validation.

## Chat History Security

Chat history can contain protected ERP data and must follow the same policy as a
new query.

Requirements:

1. A conversation belongs to an authenticated user and company.
2. History endpoints verify ownership server-side.
3. Permission changes are respected when historical data is opened.
4. Sensitive outputs have an explicit retention policy.
5. Stored content is encrypted where required.
6. Revoked users cannot access cached or historical exports.
7. Shared conversations require an explicit `SHARE` permission.

For highly sensitive resources, prefer storing the question, authorization
decision, and query reference rather than permanently storing raw result rows.
If sensitive answers are stored, reauthorize access when history is loaded.

## Caching

Authorization decisions may be cached only with a key containing:

```text
UserID
CompanyID
ResourceCode
ActionCode
DataGrain
RequestedScope
PolicyVersion
IdentityVersion
```

Use short TTLs and invalidate caches when:

- Roles or groups change
- Team membership changes
- Branch or department changes
- A policy is modified
- A user is disabled
- A session is revoked

Never cache an authorization decision using only the natural-language question.

## Audit Model

Audit both allowed and denied operations:

```text
AuditID
TraceID
SessionID
UserID
CompanyID
QuestionHash or redacted question
DetectedResources
ActualSQLResources
RequestedActions
RequestedScope
AppliedScope
DataGrain
PolicyVersion
Decision
ReasonCode
NormalizedQueryHash
RowsReturned
ExportID, when applicable
ExecutionTime
CreatedDate
```

Do not store confidential result data in authorization logs. Questions may also
contain sensitive values, so use redaction, hashing, access control, and a
defined retention period.

Policy creation, modification, assignment, and deletion must also be audited.

## Example Decisions

### Salesperson asks for own invoices

```text
Question: Show my sales invoices.
Resource: SALES
Action: READ
Requested grain: DETAIL
Requested scope: OWN
Decision: Allow if a valid own-sales grant and ownership mapping exist.
Applied filters: authenticated company and salesperson.
```

### Salesperson asks for another salesperson

```text
Question: Show Salesman B's invoices.
Resource: SALES
Action: READ
Requested grain: DETAIL
Requested scope: another salesperson
Effective permission: OWN
Decision: Deny.
```

The named salesperson is a request target, not the authenticated identity.

### Manager asks for team totals

```text
Question: Show monthly sales for my team.
Resource: SALES_ANALYTICS
Action: READ
Requested grain: SUMMARY
Requested scope: TEAM
Decision: Allow if active team membership and policy exist.
Applied filters: authenticated company and authorized team members.
```

### User asks for profit

```text
Question: Show gross profit by salesperson.
Resources: SALES_ANALYTICS and PROFITABILITY
Action: READ
Requested grain: SUMMARY
Decision: Require both resources and sensitive-field authorization.
```

### User asks to export

```text
Question: Export my sales invoices.
Resource: SALES
Actions: READ and EXPORT
Requested grain: DETAIL
Requested scope: OWN
Decision: Both actions must be allowed.
```

## Authorization Service Contract

The authorization service should accept structured input:

```json
{
  "identity": {
    "user_id": "2",
    "company_id": "COMP-001",
    "salesman_id": "S-14",
    "branch_id": "B-01",
    "role_ids": ["SALES_USER"]
  },
  "request": {
    "resources": ["SALES"],
    "actions": ["READ"],
    "data_grain": "DETAIL",
    "requested_scope": "OWN"
  },
  "sql_evidence": {
    "objects": ["dbo.V_InvoiceHeader"],
    "columns": ["InvoiceNo", "CustomerName", "NetTotal"],
    "has_aggregate": false
  }
}
```

It should return a deterministic decision:

```json
{
  "allowed": true,
  "effective_scope": "OWN",
  "effective_grain": "DETAIL",
  "required_filters": [
    {
      "attribute": "CompanyID",
      "identity_value": "company_id"
    },
    {
      "attribute": "SalesmanID",
      "identity_value": "salesman_id"
    }
  ],
  "allowed_columns": [
    "InvoiceNo",
    "CustomerName",
    "NetTotal"
  ],
  "denied_columns": [],
  "policy_version": "2026-07-25.1",
  "reason_code": "ALLOW_OWN_SALES_DETAIL"
}
```

The decision contains policy facts, not raw SQL fragments supplied by a user or
LLM.

## Implementation Order

### Phase 0: Secure identity

1. Replace request-body username trust with verified ERP authentication.
2. Bind conversations, history, downloads, and navigation to that identity.
3. Add request-level identity and tenant tests.

### Phase 1: Inventory and catalog

1. Inventory protected reporting views, tables, and columns.
2. Define business resources.
3. Document company and ownership paths.
4. Classify sensitive fields.
5. Identify resources that cannot yet be safely scoped.

### Phase 2: Policy schema

1. Add normalized resources, actions, policies, and scope bindings.
2. Reuse existing roles, groups, employees, salespeople, branches, and teams.
3. Define explicit deny and default-deny behavior.
4. Add policy-version and cache-invalidation support.

### Phase 3: Authorization service

1. Build deterministic identity and policy resolution.
2. Add preliminary request authorization.
3. Add final AST-based authorization.
4. Initially run in audit-only mode and compare decisions with expected access.

### Phase 4: Row and column enforcement

1. Enforce company isolation.
2. Enforce `OWN` scope first.
3. Add `TEAM`, `BRANCH`, and `DEPARTMENT` scopes.
4. Enforce summary/detail granularity.
5. Add sensitive-column projection or masking.
6. Revalidate all transformed SQL.

### Phase 5: Secondary channels

1. Secure exports and downloads.
2. Secure attachments.
3. Reauthorize chat history.
4. Add retention and revocation behavior.
5. Add audit monitoring and alerts.

### Phase 6: Database defense in depth

1. Introduce authorized views and SQL Server RLS where feasible.
2. Set database session context safely for pooled connections.
3. Test direct and indirect access paths.

## Required Tests

At minimum, test:

1. A salesperson can see their own records.
2. A salesperson cannot see another salesperson's records.
3. A manager can see only active team members.
4. A branch manager cannot see another branch.
5. Company isolation applies to details and aggregates.
6. Summary permission cannot return detail rows.
7. Detail permission does not automatically reveal sensitive fields.
8. Read permission does not automatically allow export.
9. SQL referencing an undeclared resource is rejected.
10. SQL using an unauthorized column is rejected.
11. Subqueries, CTEs, joins, and unions cannot bypass scope.
12. Aggregates are calculated only after row filtering.
13. Repeated narrow aggregates cannot trivially reveal an individual value.
14. Revoked permissions invalidate cached decisions.
15. Revoked users cannot reopen protected history or downloads.
16. A modified browser username cannot change authenticated identity.
17. Pooled database connections do not leak session context.
18. Missing ownership metadata results in denial.
19. Every deny produces an internal audit reason without leaking sensitive
    policy details to the user.
20. Screen links remain limited by the authenticated user's `tblMenuRights`.

## Final Requirements

The production implementation is complete only when:

- The chatbot trusts only verified server-side identity.
- `tblMenuRights` protects screens and navigation.
- Resource policies protect business data.
- Actions, grain, and scope are independently evaluated.
- RBAC grants are narrowed by trusted ABAC attributes.
- The final SQL AST is authorized before execution.
- Company and ownership filters cannot be removed by the LLM.
- Row filtering occurs before aggregation.
- Sensitive columns are projected or masked deterministically.
- Exports, attachments, history, and shared results are authorized.
- Default deny is enforced.
- Permission changes invalidate active caches and protected artifacts.
- Allowed and denied operations are audited.

The central rule is:

> Store permissions for business resources, actions, data granularity, and
> organizational scope. Never store permissions for individual questions, and
> never allow the LLM to make or bypass an authorization decision.
