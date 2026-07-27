# RAG Improvement Summary

These are the main changes made to improve PDF RAG answer accuracy compared to the previous version.

1. PDF indexing now extracts workflow meaning

   During `index_pdf.py`, the system does not store only normal text chunks. It also sends selected semantic windows to `pipeline/workflow_metadata.py` so explicit source-to-target workflows can be extracted from the PDF.

   Example:

   ```text
   Target: Sales Order
   Source: Quotation
   Action: Copy details from quotation to sales order
   Button: Quotation
   ```

2. No hardcoded quotation or sales-order rules

   The workflow logic is not written as fixed keyword or regex rules for only Sales Order and Quotation. Groq extracts workflow metadata from whatever the PDF actually documents.

   This allows the same approach to work for other documented flows such as Sales Invoice from Quotation, Sales Invoice from Enquiry, Delivery Note from Sales Order, or similar workflows.

3. Evidence validation was added

   The model output is not trusted blindly. A workflow is accepted only when the returned evidence exists in the original PDF text window.

   If Groq returns a workflow but the PDF text does not contain supporting evidence, that workflow is rejected.

4. Workflow routes are stored inside FAISS metadata

   The FAISS index now stores structured workflow metadata along with normal text chunks.

   Example metadata:

   ```text
   workflow_type: document_to_document
   target: Sales Order
   source: Quotation
   route_id: ec5c79710f5f399e
   ```

   This lets query-time retrieval understand direct workflow routes instead of treating everything as ordinary similar text.

5. Query-time workflow routing was added

   `pipeline/pdf_rag.py` now builds a route catalog from indexed workflow metadata.

   Example route catalog entries:

   ```text
   Sales Order FROM Quotation
   Sales Invoice FROM Quotation
   Sales Invoice FROM Enquiry
   Quotation Creation FROM Quotation Enquiry
   ```

   When the user asks a workflow question, the route classifier selects the closest matching route.

6. Workflow evidence is protected during retrieval

   Previously, generic screen chunks could dominate the final context. For example, generic Sales Order creation steps could be retrieved instead of the specific Sales Order from Quotation workflow.

   Now, when a workflow route is selected, that workflow evidence is kept ahead of generic chunks so the final answer uses the direct workflow steps first.

7. The answer prompt is stricter

   The final PDF answer prompt now tells the model to answer only from provided context, not from memory or training data.

   It also tells the model not to invent screen names, navigation paths, field names, button labels, or steps that are not present in the context.

8. Image extraction was restored separately

   Image extraction no longer depends on BLIP caption success. Text indexing and image extraction are handled independently.

   The existing `.env` image path was preserved:

   ```env
   PDF_IMAGES_DIR=..\MyzzBooks\images\chatbotimages
   ```

## Result

Previously, RAG only knew that a chunk was semantically similar to the question.

Now, RAG understands documented business workflows as structured source-to-target routes with target, source, action, button, steps, and evidence.

That is why a question like `how can I create sales order from quotation` can now return the direct Quotation button workflow instead of generic Sales Order creation steps.
