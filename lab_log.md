# Lab Log – CampusHelp AI

### 1. Example of Hallucination: No RAG vs Hybrid RAG

I tested the question: **"How many calendar days before the last day of classes must the course instructor finalize attendance, and to whom must the attendance record be reported?"**

In No RAG mode, the LLM generated an incorrect response. It claimed that attendance must be finalised five calendar days before the last day of classes and that the attendance record must be submitted to the Registrar's Office. These details were not supported by the campus handbook.

When I used Hybrid RAG, the system retrieved the relevant passage from the handbook and provided it to the LLM as context. The generated answer correctly stated that attendance must be finalised three calendar days before the last day of classes and reported in writing to the Head of Department (HOD).

This demonstrates how RAG reduces hallucination by retrieving relevant information from a trusted knowledge source and grounding the LLM's response in that information rather than relying solely on its pretrained knowledge.

## 2. Comparison of Keyword, Semantic and Hybrid Search

I tested four questions using all three retrieval methods.

- **Keyword Search:** It was useful for exact terms and form-related queries. For the Form-12B question, it retrieved other form-related passages, but it did not find the actual explanation of Form-12B. Therefore, it did not fully answer the query.

- **Semantic Search:** It performed better for conceptual and paraphrased questions. For the question about missing a test due to illness, it retrieved the passage explaining the make-up examination procedure. It also retrieved the passage mentioning the illustrative 9:00 PM hostel entry time, which Keyword Search missed.

- **Hybrid Search:** It combined Keyword and Semantic rankings using Reciprocal Rank Fusion (RRF). It retrieved useful information for the medical absence question, including the make-up examination passage. However, it did not always rank the most relevant passage first. For example, it missed the explicit hostel entry-time passage in its top three results.

Overall, Semantic Search performed best on the tested conceptual and factual questions. Keyword Search was useful for matching exact terminology, while Hybrid Search provided a combination of both retrieval approaches. However, none of the methods consistently produced the best results for every query.

## 3. Handling Unanswerable Questions

I tested the application with an unanswerable question: Who won 2010 FIFA world cup?

my application responded with : I could not find this information in the campus handbook.

It is what we want. The model should not invent answers on its own ,it should only answer when 
the information is available in the provided context.

## Conclusion

Through this assignment, I understood how document loading, chunking, embeddings, vector databases, BM25 retrieval and Reciprocal Rank Fusion work together in a RAG pipeline. I also observed that retrieval quality directly affects the quality of the generated answer. RAG helps reduce hallucinations by grounding responses in retrieved documents, although its effectiveness depends on retrieving the correct information.