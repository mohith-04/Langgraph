import gradio as gr
from research_assistant.graph.workflow import build_workflow

workflow = build_workflow()

def run_assistant(request, files, approval):
    paths = [f.name for f in (files or [])]
    initial = {
        "user_request": request,
        "uploaded_files": paths,
        "approval_status": approval,
        "research_iterations": 0,
        "web_results": [],
        "document_results": [],
        "errors": []
    }
    result = workflow.invoke(initial)
    return result.get("final_report", str(result)), result

def launch():
    with gr.Blocks(title="AI Research & Task Assistant") as demo:
        gr.Markdown("# AI-Powered Research and Task Assistant")
        request = gr.Textbox(label="What would you like to research or plan?", lines=4)
        files = gr.File(label="Upload PDF documents (optional)", file_count="multiple", type="filepath")
        approval = gr.Dropdown(["approved", "pending"], value="approved", label="Approval status")
        run = gr.Button("Run assistant")
        report = gr.Markdown(label="Result")
        details = gr.JSON(label="Workflow state")
        run.click(run_assistant, [request, files, approval], [report, details])
    demo.launch(share=True)
