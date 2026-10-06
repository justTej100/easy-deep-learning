import { describe, expect, it } from "vitest";
import { listed } from "@/core/groups";
import { SHOWCASE } from "@/core/templates";

describe("the list of famous networks", () => {
  const all = SHOWCASE.map(listed);
  const groupOf = (id: string) => all.find((n) => n.id === id)?.group;

  it("sorts networks by what they do", () => {
    expect(groupOf("resnet")).toBe("see");
    expect(groupOf("yolo11")).toBe("find");
    expect(groupOf("unet")).toBe("make");
    expect(groupOf("clip")).toBe("words");
    expect(groupOf("gpt2")).toBe("text");
  });
});
