import { app } from "../../scripts/app.js";

function binaryTracing(node) {
    const widgets = node.widgets ?? [];
    const clustering = widgets.find(w => w.name === "clustering")?.value;
    const mode = widgets.find(w => w.name === "mode")?.value;
    return clustering === "bw" || mode === "lineart";
}

function updateBinaryThreshold(node) {
    const threshold = node.widgets?.find(w => w.name === "binary_threshold");
    if (!threshold) return;
    threshold.disabled = !binaryTracing(node);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ComfyUI.VTracer.ConditionalInputs",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "VTracerImageToSVG") return;

        const originalCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            originalCreated?.apply(this, args);
            const node = this;
            for (const name of ["clustering", "mode"]) {
                const widget = this.widgets?.find(w => w.name === name);
                if (!widget) continue;
                const callback = widget.callback;
                widget.callback = function (...callbackArgs) {
                    callback?.apply(this, callbackArgs);
                    updateBinaryThreshold(node);
                };
            }
            updateBinaryThreshold(this);
        };

        const originalConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            originalConfigure?.apply(this, args);
            updateBinaryThreshold(this);
        };
    }
});
