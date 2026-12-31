"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(
    path.join(__dirname, "..", "js", "conditional_inputs.js"), "utf8"
).replace(/^import [^\n]+\n/gm, "");

function loadExtension() {
    let extension;
    vm.runInNewContext(source, {
        app: { registerExtension(value) { extension = value; } }
    });
    return extension;
}

function nodePrototype(extension, name = "VTracerImageToSVG") {
    const nodeType = { prototype: {} };
    extension.beforeRegisterNodeDef(nodeType, { name });
    return nodeType.prototype;
}

function makeNode(prototype, clustering, mode) {
    const node = Object.create(prototype);
    node.widgets = [
        { name: "clustering", value: clustering },
        { name: "mode", value: mode },
        { name: "binary_threshold", value: 128 }
    ];
    node.setDirtyCanvas = function () { this.dirty = (this.dirty ?? 0) + 1; };
    return node;
}

test("binary_threshold is disabled unless clustering is bw or mode is lineart", () => {
    const prototype = nodePrototype(loadExtension());
    const node = makeNode(prototype, "color-cluster", "spline");
    node.onNodeCreated();
    const widget = name => node.widgets.find(w => w.name === name);
    const threshold = widget("binary_threshold");
    assert.equal(threshold.disabled, true);
    assert.equal(threshold.hidden, undefined);

    widget("clustering").value = "bw";
    widget("clustering").callback("bw");
    assert.equal(threshold.disabled, false);

    widget("clustering").value = "watershed";
    widget("clustering").callback("watershed");
    assert.equal(threshold.disabled, true);

    widget("mode").value = "lineart";
    widget("mode").callback("lineart");
    assert.equal(threshold.disabled, false);

    widget("mode").value = "spline";
    widget("mode").callback("spline");
    assert.equal(threshold.disabled, true);
    assert.ok(node.dirty > 0);
});

test("configured workflows enable binary_threshold when binary tracing is active", () => {
    const prototype = nodePrototype(loadExtension());
    const node = makeNode(prototype, "bw", "spline");
    node.onConfigure();
    assert.equal(node.widgets.find(w => w.name === "binary_threshold").disabled, false);
});

test("existing callbacks still run", () => {
    const prototype = nodePrototype(loadExtension());
    const node = makeNode(prototype, "color-cluster", "spline");
    let called = 0;
    const clustering = node.widgets.find(w => w.name === "clustering");
    clustering.callback = function (...args) {
        called++;
        assert.equal(args[0], "bw");
        assert.equal(this, clustering);
    };
    node.onNodeCreated();
    clustering.value = "bw";
    clustering.callback("bw");
    assert.equal(called, 1);
});

test("other nodes are untouched", () => {
    const prototype = nodePrototype(loadExtension(), "OtherNode");
    assert.equal(prototype.onNodeCreated, undefined);
    assert.equal(prototype.onConfigure, undefined);
});
