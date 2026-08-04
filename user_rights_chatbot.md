# Chatbot User Rights Design

## Purpose

The ERP chatbot must enforce the same access restrictions as the ERP system, but
screen/menu rights alone are not enough. The chatbot can answer questions by
generating SQL over reporting views, so it needs backend data authorization in
addition to the existing UI rights.

## Existing ERP Rights Tables

### tblWebMenuHTML

Columns:

```text
menuid
menuname
menulocation
parentid
restricted
Mkey
```

Purpose:

```text
This is the ERP menu/form master.
It tells which menus and forms exist, their display names, locations, parent
menu relationship, and whether a menu is restricted.
```

Typical use:

```text
Can the system identify the Sales Invoice menu?
Where is the Receipts form located?
Which parent menu/module owns this form?
```

### tblMenuRights

Columns:

```text
userkeycode
menuid
modification
defaultpage
```

Purpose:

```text
This stores user-wise menu/form rights.
It decides whether a user can access a menu/form and what kind of modification
rights are available for that menu.
```

Typical use:

```text
Can this user open Sales Invoice?
Can this user access Receipts?
Is this form the user's default page?
```

### tbluserformsettings

Columns:

```text
formname
groupname
type
name
show
usergroup
idclass
```

Purpose:

```text
This stores user-group/form/control visibility settings.
It controls whether a button, label, field, column, or other UI control is shown
or hidden for a user group on a specific form.
```

Typical use:

```text
Show or hide a button for a user group.
Show or hide a label/field/column on a form.
Apply form-control visibility based on group-level rights.
```

### tbluserformdetails

Columns:

```text
formname
groupname
type
name
idclass
```

Purpose:

```text
This is the master/listing of controls available on each form.
It describes which buttons, labels, fields, columns, and controls exist inside a
form.
```

Typical use:

```text
Know which controls exist in Sales Invoice, Receipts, Product Master, and other
forms.
Use this as the source for form-control metadata.
```

## What The Existing Tables Protect

The existing tables protect:

```text
Menu access
Form access
Button visibility
Label visibility
Field/control visibility
Default page behavior
```

They are useful for UI and screen authorization.

They do not fully protect chatbot data access, because the chatbot may generate
SQL directly over reporting views without opening a form.

Example risk:

```text
A salesman may not be allowed to view another salesman's profit in the ERP UI.
But if the chatbot generates a query over a sales/profit view without row-level
filters, the salesman could still see restricted data.
```

## Required Chatbot Authorization Layer

The chatbot needs a backend authorization layer based on business resources,
actions, data grain, scope, and sensitive fields.

The LLM may help understand the question, but the final authorization decision
must be deterministic and enforced by backend code before SQL execution.

## Business Resources

A business resource is a protected data area, not an individual user question.

Examples:

```text
SALES
SALES_ORDER
SALES_RETURN
QUOTATION
RECEIPT
CUSTOMER
SUPPLIER
INVENTORY
PURCHASE
RECEIVABLES
PAYABLES
PROFITABILITY
BANK
LEDGER
REPORTING
```

These resources can grow over time as more views and modules are added.

## New Table 1: tblChatbotResources

Purpose:

```text
Stores the list of protected chatbot business resources.
```

Suggested columns:

```text
ResourceCode
ResourceName
Description
IsActive
CreatedDate
ModifiedDate
```

Example:

```text
SALES              Sales transaction data
CUSTOMER           Customer master and customer-related data
INVENTORY          Stock and warehouse data
PROFITABILITY      Cost, margin, profit, and profitability data
RECEIVABLES        Outstanding, collection, and aging data
```

## New Table 2: tblChatbotResourceObjects

Purpose:

```text
Maps each business resource to the database views used by the chatbot.
```

In this ERP chatbot, the mapping should mainly target views, because the chatbot
uses reporting views instead of direct base tables.

Suggested columns:

```text
ResourceObjectID
ResourceCode
ObjectName
ObjectType
CompanyColumn
SalesmanColumn
BranchColumn
DepartmentColumn
IsActive
```

Example:

```text
SALES          V_InvoiceHeader          VIEW
SALES          V_InvoiceDetail          VIEW
SALES_RETURN   V_SalesReturnHeader      VIEW
QUOTATION      V_QuotationHeader        VIEW
CUSTOMER       V_CustomerMaster         VIEW
INVENTORY      V_StockSummary           VIEW
PROFITABILITY  V_SalesProfit            VIEW
```

This lets the system inspect generated SQL and identify which protected
resources are being accessed.

## New Table 3: tblUserBusinessIdentity

Purpose:

```text
Maps the logged-in ERP user to trusted business identity values.
```

Suggested columns:

```text
userkeycode
companyid
salesmanid
employeeid
branchid
departmentid
usergroup
isactive
```

Example:

```text
userkeycode  companyid  salesmanid  branchid  departmentid
15           C01        S001        B01       D01
16           C01        S002        B01       D01
```

This table tells the backend what `OWN`, `BRANCH`, and `DEPARTMENT` mean for the
authenticated user.

Important:

```text
The chatbot must not trust username, salesman name, branch, or group values sent
from browser localStorage or request body.
The backend must derive identity from a trusted server-side session/token and
database mapping.
```

## New Table 4: tblChatbotPolicies

Purpose:

```text
Stores which user, user group, or role can access which resource, at what level
and scope.
```

Suggested columns:

```text
PolicyID
PrincipalType
PrincipalID
ResourceCode
ActionCode
DataGrain
ScopeType
Effect
EffectiveFrom
EffectiveTo
IsActive
CreatedBy
CreatedDate
ModifiedBy
ModifiedDate
```

Principal examples:

```text
USER
USERGROUP
ROLE
```

Action examples:

```text
READ
EXPORT
VIEW_SENSITIVE
```

DataGrain examples:

```text
SUMMARY
DETAIL
NONE
```

ScopeType examples:

```text
OWN
BRANCH
DEPARTMENT
COMPANY
```

Effect examples:

```text
ALLOW
DENY
```

Example policies:

```text
USERGROUP  Salesman  SALES          READ  DETAIL   OWN      ALLOW
USERGROUP  Salesman  PROFITABILITY  READ  NONE     OWN      DENY
USERGROUP  Manager   SALES          READ  DETAIL   BRANCH   ALLOW
USERGROUP  Manager   PROFITABILITY  READ  SUMMARY  BRANCH   ALLOW
USERGROUP  Admin     SALES          READ  DETAIL   COMPANY  ALLOW
USERGROUP  Admin     PROFITABILITY  READ  DETAIL   COMPANY  ALLOW
```

## New Table 5: tblChatbotSensitiveFields

Purpose:

```text
Marks columns that need extra permission before the chatbot can display them.
```

Suggested columns:

```text
SensitiveFieldID
ResourceCode
ObjectName
ColumnName
Classification
RequiredAction
MaskingStrategy
IsActive
```

Example:

```text
PROFITABILITY  V_SalesProfit      ProfitAmount     PROFIT      VIEW_SENSITIVE
PROFITABILITY  V_SalesProfit      CostAmount       COST        VIEW_SENSITIVE
SALES          V_InvoiceHeader    Commission       COMMISSION  VIEW_SENSITIVE
BANK           V_BankLedger       AccountNumber    BANK        VIEW_SENSITIVE
```

## Why Actions Are Needed

Currently the chatbot mainly answers questions, so the first required action is:

```text
READ
```

But action separation is still useful because later the same chatbot may support:

```text
Export to Excel
Download report
Print document
View sensitive data
```

Recommended first actions:

```text
READ
EXPORT
VIEW_SENSITIVE
```

`PRINT` and `DOWNLOAD` can be added later if those features are exposed through
the chatbot.

## Why Data Grain Is Needed

Some users may be allowed to see totals but not document-level rows.

Example:

```text
SUMMARY
    totals, counts, KPIs, grouped values

DETAIL
    invoice list, customer ledger rows, item rows, document-level details
```

Example policy:

```text
Manager can see branch sales SUMMARY.
Manager cannot see every invoice DETAIL unless separately allowed.
```

## Why Scope Is Needed

Scope decides whose data the user can see.

```text
OWN
    only records owned by the logged-in user, employee, or salesman

BRANCH
    records belonging to the logged-in user's branch

DEPARTMENT
    records belonging to the logged-in user's department

COMPANY
    all allowed records inside the authenticated company
```

Example:

```text
A salesman with SALES READ DETAIL OWN can see only their own invoices.
A branch manager with SALES READ SUMMARY BRANCH can see branch totals.
An admin with SALES READ DETAIL COMPANY can see all company sales details.
```

## Runtime Flow

### 1. Authenticate The User

The backend identifies the real logged-in ERP user.

Example:

```text
userkeycode = 15
```

### 2. Build Identity Context

Read trusted business identity:

```text
companyid = C01
salesmanid = S001
branchid = B01
departmentid = D01
usergroup = Salesman
```

### 3. Understand The Question

Example question:

```text
show sales profit this month
```

Detected access need:

```text
Resources: SALES, PROFITABILITY
Action: READ
DataGrain: SUMMARY
Scope: OWN, BRANCH, or COMPANY depending on wording and policy
Sensitive: yes, because profit is requested
```

### 4. Check Chatbot Policies

The backend checks:

```text
Does this user/group have READ permission for SALES?
Does this user/group have READ permission for PROFITABILITY?
Does this user/group have VIEW_SENSITIVE permission for profit/cost fields?
What is the maximum allowed scope?
What is the maximum allowed grain?
```

If permission is missing, deny before running SQL.

### 5. Generate SQL

The NL2SQL system generates SQL using allowed views.

### 6. Inspect Final SQL

Before execution, inspect the generated SQL:

```text
Which views are used?
Which columns are selected?
Does it use sensitive fields?
Does it require detail-level access?
Does it include required company/salesman/branch filters?
```

If the SQL accesses an unauthorized view or column, reject it.

### 7. Apply Mandatory Filters

The backend must enforce row filters from authenticated identity, not from the
user question.

OWN example:

```sql
WHERE SalesmanID = @AuthenticatedSalesmanID
```

BRANCH example:

```sql
WHERE BranchID = @AuthenticatedBranchID
```

COMPANY example:

```sql
WHERE CompanyID = @AuthenticatedCompanyID
```

The LLM must not be trusted to add or preserve these filters by itself.

### 8. Execute Only Authorized SQL

Only after authorization, SQL validation, and mandatory filters are complete
should the query run.

## Examples

### Allowed

User:

```text
show my sales this month
```

Policy:

```text
SALES READ SUMMARY OWN ALLOW
```

Enforced SQL condition:

```sql
SalesmanID = @AuthenticatedSalesmanID
```

Decision:

```text
Allowed
```

### Denied

User:

```text
show all salesmen profit
```

Required:

```text
SALES READ SUMMARY COMPANY
PROFITABILITY READ SUMMARY COMPANY
VIEW_SENSITIVE
```

If the user has only:

```text
SALES READ DETAIL OWN
```

Decision:

```text
Denied
```

### Partial Or Denied

User:

```text
show customer outstanding with profit
```

If the user can view receivables but not profit:

```text
RECEIVABLES allowed
PROFITABILITY denied
```

The system may either:

```text
Return only authorized receivable data and clearly omit profit
```

or:

```text
Deny the full request if partial output would be misleading or reveal sensitive
information indirectly.
```

## How Existing Tables Should Be Used With Chatbot

```text
tblWebMenuHTML
    menu/form catalog and navigation metadata

tblMenuRights
    whether the authenticated user can access a menu/form

tbluserformdetails
    which controls exist in each form

tbluserformsettings
    which controls are visible for a user group

tblChatbotResources
    protected business data areas

tblChatbotResourceObjects
    resource-to-view mapping

tblChatbotPolicies
    chatbot data permission rules

tblUserBusinessIdentity
    trusted user-to-salesman/branch/company mapping

tblChatbotSensitiveFields
    sensitive columns needing extra permission
```

## Frontend Rights Array

The current system stores user rights in an array during page load. That is fine
for UI display.

Use it for:

```text
showing/hiding menus
showing/hiding buttons
showing/hiding fields
```

Do not use it as the final chatbot security authority.

Reason:

```text
Frontend arrays, localStorage, and request-body usernames can be modified by the
user.
```

The backend must always resolve and enforce permissions from trusted
server-side identity and database rules.

## Recommended First Implementation

Start with a small but strong model.

Resources:

```text
SALES
CUSTOMER
INVENTORY
RECEIVABLES
PURCHASE
PROFITABILITY
```

Actions:

```text
READ
EXPORT
VIEW_SENSITIVE
```

Data grain:

```text
SUMMARY
DETAIL
```

Scope:

```text
OWN
BRANCH
COMPANY
```

Initial enforcement:

```text
Always enforce company filter.
For OWN access, enforce authenticated salesman/employee filter.
For BRANCH access, enforce authenticated branch filter.
Block sensitive columns unless VIEW_SENSITIVE is allowed.
Block export unless EXPORT is allowed.
Map every generated SQL view to a known chatbot resource.
Reject SQL using unknown or unauthorized views.
```

## Final Rule

```text
LLM = interprets the user's question.
Chatbot policy service = decides permission.
SQL validator = checks the final generated SQL.
Backend = applies mandatory filters.
Database = receives only authorized SQL.
```

The permission decision must not depend on natural-language wording alone and
must not be delegated to the LLM.
