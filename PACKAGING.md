# 离线分发记录

- 上游包 `comfyui-string-tools@0.0.6`，作者 Taremin。保留原 MIT 许可证和版权声明。
- 上游提交 [3c2a3f71c79d91fc31ceece99b150c414eb52913](https://github.com/Taremin/comfyui-string-tools/commit/3c2a3f71c79d91fc31ceece99b150c414eb52913)。Python 入口、前端 JS、TypeScript 入口和许可证已与该提交比对。
- 官方 [Registry 条目](https://registry.comfy.org/nodes/comfyui-string-tools) 和 [发布 ZIP](https://cdn.comfy.org/taremin/comfyui-string-tools/0.0.6/node.zip)，输入 SHA-256 为 `2d70021be519c1cec16e0ac4c396029a75157e7d8cbb821bb54b88b17241c0b2`。
- 发布为 `thirdparty/comfyui-string-tools-offline@0.0.6`。保留正常工作流的节点 ID、接口及构建好的浏览器扩展。移除测试钩子、开发测试和 CI 文件。
- 宿主仅需 ComfyUI 和 Python 标准库 `re`、`random`。ZIP 附带已构建的 JS 和 TypeScript 源码，无编译或安装钩子。
- 验收用例覆盖动态文本输入顺序、分隔符及固定种子选择。

## Previous release acceptance

- Platform: Linux x86_64 (Ubuntu 24.04), 3.12.3 (main, Nov 25 2026, 18:13:16) [GCC 13.3.0] 2.14.1+cpu glibc 2.39.
- Manager 4.6 and comfy-cli 1.29.0 rejected an incorrect ZIP digest and installed the validated artifact without pip, uv or node install hooks. The tool and application Python distributions were unchanged.
- ComfyUI registered the expected node IDs with external networking disabled.
- Representative workflow passed: join two strings using a supplied separator.

## 0.0.7 memory checks

Previous private ZIP: `0.0.6`, SHA-256 `d9e8a211e0deb1178aa0621d00bc686871f767da5b3eca839c3a3083a1655c0d`. CPU-only string nodes preflight dynamic input lists and projected joins, including separators. List operations cap entries at 16,384 and joins cap output at 16 Mi characters. Balanced-choice diagnostics retain bounded recent counters and cannot influence the selected value. Prompt weight traversal memoizes nodes and rejects excessive depth or cycles. The package does not use GPU memory.

Maintenance repository: https://github.com/allenflux/comfyui-string-tools-offline
Upstream repository: https://github.com/Taremin/comfyui-string-tools

## Memory acceptance

- Workflow checks ran without external network on Linux x86_64, Python 3.12 and PyTorch CPU.
- The real ComfyUI RAM guard accepted a request at its estimated budget and rejected a request one byte above the injected available RAM, before the guarded allocation. The next small workflow succeeded in the same service process.
- Probed guard: String Tools Concat result (296 bytes).
- Observed service and container metrics: cgroup_limit=2621440000 bytes, cgroup_peak=523997184 bytes, VmHWM:	  554596 kB, oom_kill_delta=0.
- The node path exercised here uses CPU memory.
- Representative workflow passed: join two strings using a supplied separator.
