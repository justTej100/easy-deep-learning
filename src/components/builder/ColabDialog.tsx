import { resolveData } from "@/core/datasets";
import type { Project } from "@/core/types";
import { COLAB_URL, saveNotebook } from "./colab";
import { Modal } from "./Modal";

export function ColabDialog({ project, file, onClose }: { project: Project; file: string; onClose: () => void }) {
  const d = resolveData(project.data);
  return (
    <Modal title="Train it in Google Colab" onClose={onClose}>
      <p>Colab is free, runs in your browser and has a GPU. Your notebook has just been downloaded.</p>
      <ol className="steps">
        <li>
          <strong>Open Colab</strong> and sign in with Google.
        </li>
        <li>
          Choose <strong>Upload notebook</strong> and pick <code>{file}</code> from your downloads.
        </li>
        {d.id === "csv" && (
          <li>
            Open the <strong>Files</strong> panel on the left and upload your spreadsheet as <code>data.csv</code>.
          </li>
        )}
        {d.id === "images" && (
          <li>
            Open the <strong>Files</strong> panel on the left and upload your pictures to <code>data/train</code> and <code>data/test</code>.
          </li>
        )}
        <li>
          Choose <strong>Runtime, Run all</strong>. Accuracy prints after every epoch.
        </li>
      </ol>
      <div className="row">
        <a className="btn primary" href={COLAB_URL} target="_blank" rel="noreferrer">
          Open Colab
        </a>
        <button type="button" className="btn" onClick={() => saveNotebook(project)}>
          Download again
        </button>
      </div>
    </Modal>
  );
}
