import { describe, expect, it } from "vitest";
import { GROUPS, MADE_FOR, listed } from "@/core/groups";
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
    expect(groupOf("whisper")).toBe("signals");
    expect(groupOf("pi0")).toBe("act");
    expect(groupOf("tabm")).toBe("numbers");
  });

  it("names only networks that exist, and fills every group", () => {
    expect(Object.values(MADE_FOR).flat().filter((id) => !groupOf(id))).toEqual([]);
    for (const { id } of GROUPS) expect(all.filter((n) => n.group === id).length, id).toBeGreaterThan(2);
  });
});
