import { resolveData } from "@/core/datasets";
import type { Project } from "@/core/types";
import { COLAB_URL, saveNotebook } from "./colab";
import { Modal } from "./Modal";

const RESULT = {
  classify: "Accuracy prints after every epoch.",
  detect: "When it finishes, it draws the boxes it found.",
  write: "When it finishes, it writes a few lines for you.",
  play: "The average reward prints after every epoch. When it finishes, it plays one game for you.",
};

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
        {d.id === "boxes" && (
          <li>
            Open the <strong>Files</strong> panel on the left and upload pictures to <code>data/images/train</code> and <code>data/images/val</code>, and their labels to <code>data/labels/train</code> and <code>data/labels/val</code>.
          </li>
        )}
        {d.id === "text" && (
          <li>
            To use your own writing, open the <strong>Files</strong> panel on the left and upload it as <code>data.txt</code>. Skip this to use Shakespeare.
          </li>
        )}
        <li>
          Choose <strong>Runtime, Run all</strong>. {RESULT[d.task]}
        </li>
      </ol>
      <div className="row">
        <a className="btn primary" href={COLAB_URL} target="_blank" rel="noreferrer">
          Open Colab
        </a>
        <button type="button" className="btn" onClick={() => void saveNotebook(project)}>
          Download again
        </button>
      </div>
    </Modal>
  );
}
