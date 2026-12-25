// Core ML runner with in-process IOReport energy + DRAM byte counters.
// Public Core ML only; libIOReport is used for counters only.
// Build: clang -O2 -c ioreport_energy.c -o ior.o && \
//        swiftc -O -swift-version 5 anerun.swift ior.o -L"$(xcrun --show-sdk-path)/usr/lib" -lIOReport -o "$ANE_WORK/anerun"
// anerun MODEL.mlpackage UNITS(ane|gpu|cpu|all) SECS [--period S] [--burst N] [--dump F] [--noplan] [--gaps 0,1,5 --gapbudget S] [--at EPOCH] [--tail S]
// anerun idle SECS
// One JSON line on stdout. Latency is wall time of a synchronous prediction with preallocated
// input and output backings, so dispatch cost is included.
import CoreML
import Foundation

@_silgen_name("ior_open") func ior_open() -> Int32
@_silgen_name("ior_sample") func ior_sample(_ b: UnsafeMutablePointer<CChar>, _ n: Int32) -> Int32
let ibuf = UnsafeMutablePointer<CChar>.allocate(capacity: 1 << 18)
// "GPU Energy" (nJ) is the fine-grained duplicate of "GPU"; only one is kept.
let rails = ["ANE", "GPU Energy", "CPU Energy", "DRAM", "DCS", "AMCC", "DISP"]
let bw = ["ANE DCS RD", "ANE DCS WR", "ANE AF RD", "GFX DCS RD", "GFX DCS WR", "DCS RD", "DCS WR"]
func counters() -> [String: Double] {  // rails in mJ, bw in bytes
    _ = ior_sample(ibuf, 1 << 18)
    var r: [String: Double] = [:]
    for l in String(cString: ibuf).split(separator: "\n") {
        let f = l.split(separator: "\t", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
        guard f.count == 3, rails.contains(f[0]) || bw.contains(f[0]), let v = Double(f[2]) else { continue }
        let s = f[1] == "nJ" ? 1e-6 : (f[1] == "uJ" ? 1e-3 : 1.0)
        r[f[0], default: 0] += v * s
    }
    return r
}
// synchronous wrappers: the async overload would add executor hops to the latency
func pred(_ m: MLModel, _ i: MLFeatureProvider, _ o: MLPredictionOptions) throws -> MLFeatureProvider { try m.prediction(from: i, options: o) }
func nap(_ s: Double) { Thread.sleep(forTimeInterval: s) }
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }
func pct(_ v: [Double], _ p: Double) -> Double { let s = v.sorted(); return s[min(s.count - 1, Int(p * Double(s.count)))] }
// [process footprint, process resident, system wired, system free+inactive], MB
func mem() -> [Double] {
    var i = task_vm_info_data_t(); var c = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / 4)
    _ = withUnsafeMutablePointer(to: &i) { p in p.withMemoryRebound(to: integer_t.self, capacity: Int(c)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &c) } }
    var v = vm_statistics64_data_t(); var vc = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / 4)
    _ = withUnsafeMutablePointer(to: &v) { p in p.withMemoryRebound(to: integer_t.self, capacity: Int(vc)) {
        host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &vc) } }
    let pg = Double(vm_kernel_page_size) / 1e6
    return [Double(i.phys_footprint) / 1e6, Double(i.resident_size) / 1e6, Double(v.wire_count) * pg,
            Double(v.free_count + v.inactive_count) * pg]
}

let a = CommandLine.arguments
func opt(_ k: String) -> String? { if let i = a.firstIndex(of: k), i + 1 < a.count { return a[i + 1] }; return nil }
let iorc = ior_open()
var o: [String: Any] = [:]
func put(_ e0: [String: Double], _ e1: [String: Double], _ dt: Double) {
    var r: [String: Double] = [:], b: [String: Double] = [:]
    for k in rails { r[k] = ((e1[k] ?? 0) - (e0[k] ?? 0)) / 1000 / dt }
    for k in bw where e0[k] != nil { b[k] = (e1[k]! - e0[k]!) / 1e9 / dt }
    o["W"] = r; o["GBs"] = b
}
func emit() { let d = try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]); print(String(data: d, encoding: .utf8)!) }

if a[1] == "idle" {
    if let at = opt("--at") { nap(max(0, Double(at)! - Date().timeIntervalSince1970)) }
    let e0 = counters(), t0 = now(); Thread.sleep(forTimeInterval: Double(a[2])!); let e1 = counters(), t1 = now()
    o = ["model": "idle", "units": "none", "wall": t1 - t0, "ior": Int(iorc)]; put(e0, e1, t1 - t0); emit(); exit(0)
}
let units: MLComputeUnits = ["ane": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all][a[2]]!
let secs = Double(a[3])!
o["model"] = URL(fileURLWithPath: a[1]).deletingPathExtension().lastPathComponent; o["units"] = a[2]
let sem = DispatchSemaphore(value: 0)
Task.detached {
    do {
        let src = URL(fileURLWithPath: a[1])
        let comp = src.deletingPathExtension().appendingPathExtension("mlmodelc")
        if !FileManager.default.fileExists(atPath: comp.path) {
            let c = try await MLModel.compileModel(at: src); try FileManager.default.moveItem(at: c, to: comp)
        }
        let cfg = MLModelConfiguration(); cfg.computeUnits = units
        var t = now(); let m0 = mem()
        let m = try await MLModel.load(contentsOf: comp, configuration: cfg)
        o["load_s"] = now() - t; let m1 = mem()
        // inputs: fixed pseudo-random, unit variance for x, ~1/sqrt(n) for a second (matmul) input
        var feats: [String: MLFeatureValue] = [:]
        var st: UInt64 = 88172645463325252
        func u01() -> Float { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return Float(st >> 40) / Float(1 << 24) }
        for (n, d) in m.modelDescription.inputDescriptionsByName.sorted(by: { $0.key < $1.key }) {
            let c = d.multiArrayConstraint!; let arr = try MLMultiArray(shape: c.shape, dataType: c.dataType)
            let sc: Float = n == "y" ? 1.05 / Float(c.shape.last!.intValue).squareRoot() : 1
            arr.withUnsafeMutableBufferPointer(ofType: Float16.self) { p, _ in
                for i in 0..<p.count { p[i] = Float16(sc * (-2 * log(max(u01(), 1e-7))).squareRoot() * cos(6.2831853 * u01())) }
            }
            feats[n] = MLFeatureValue(multiArray: arr)
        }
        let inp = try MLDictionaryFeatureProvider(dictionary: feats)
        let (on, od) = m.modelDescription.outputDescriptionsByName.first!
        let po = MLPredictionOptions()
        let oa = try MLMultiArray(shape: od.multiArrayConstraint!.shape, dataType: od.multiArrayConstraint!.dataType)
        po.outputBackings = [on: oa]
        // warm-up: at least 5 calls and 0.5 s
        t = now(); var k = 0
        while k < 5 || now() - t < 0.5 { _ = try pred(m, inp, po); k += 1 }
        // wake latency: first call after an idle gap, and the call right after it. Rounds interleave gaps.
        if let gs = opt("--gaps") {
            let gaps = gs.split(separator: ",").map { Double($0)! }; let budget = Double(opt("--gapbudget") ?? "40")!
            var first: [String: [Double]] = [:], second: [String: [Double]] = [:]
            for r in 0..<100 { for g in gaps where Double(r) * max(g, 0.4) < budget || r < 3 {
                nap(g); let s = now(); _ = try pred(m, inp, po); let e = now(); _ = try pred(m, inp, po)
                first["\(g)", default: []].append((e - s) * 1e3); second["\(g)", default: []].append((now() - e) * 1e3)
            } }
            o["wake_first_ms"] = first; o["wake_second_ms"] = second
        }
        // --at EPOCH: keep running until the shared start time; --tail S: keep running after the window.
        if let at = opt("--at") { while Date().timeIntervalSince1970 < Double(at)! { _ = try pred(m, inp, po) } }
        var lat: [Double] = []
        let period = Double(opt("--period") ?? "0")!, burst = Int(opt("--burst") ?? "1")!
        o["t_start"] = Date().timeIntervalSince1970
        let e0 = counters(), t0 = now()
        var tick = t0
        while now() - t0 < secs {
            for _ in 0..<burst { let s = now(); _ = try pred(m, inp, po); lat.append(now() - s) }
            if period > 0 { tick += period; let w = tick - now(); if w > 0 { nap(w) } }
        }
        let t1 = now(), e1 = counters(); let m2 = mem()
        if let tl = opt("--tail") { let z = now(); while now() - z < Double(tl)! { _ = try pred(m, inp, po) } }
        o["mem_MB_footprint_rss_syswired_sysavail"] = ["before": m0, "loaded": m1, "ran": m2]
        o["n"] = lat.count; o["wall"] = t1 - t0
        for (nm, p) in [("p05_ms", 0.05), ("p25_ms", 0.25), ("p50_ms", 0.5), ("p75_ms", 0.75), ("p95_ms", 0.95)] { o[nm] = pct(lat, p) * 1e3 }
        o["busy"] = lat.reduce(0, +) / (t1 - t0)
        put(e0, e1, t1 - t0)
        var ss = 0.0, bad = 0, nn = 0
        var out: [Float] = []
        oa.withUnsafeBufferPointer(ofType: Float16.self) { p in
            for v in p { let f = Float(v); if !f.isFinite { bad += 1 }; ss += Double(f * f); nn += 1; out.append(f) }
        }
        o["out_rms"] = bad == 0 ? (ss / Double(nn)).squareRoot() : -1; o["out_bad"] = bad
        if let f = opt("--dump") { try out.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: f)) }
        if !a.contains("--noplan") {
            let plan = try await MLComputePlan.load(contentsOf: comp, configuration: cfg)
            var cnt: [String: Int] = [:], sup = 0
            if case .program(let p) = plan.modelStructure {
                for op in p.functions["main"]!.block.operations {
                    guard let u = plan.deviceUsage(for: op) else { continue }
                    if u.supported.contains(where: { if case .neuralEngine = $0 { return true }; return false }) { sup += 1 }
                    let d: String
                    switch u.preferred { case .neuralEngine: d = "ANE"; case .gpu: d = "GPU"; case .cpu: d = "CPU"; @unknown default: d = "?" }
                    cnt["\(d):\(op.operatorName)", default: 0] += 1
                }
            }
            o["plan"] = cnt; o["ane_supported_ops"] = sup
        }
    } catch { o["error"] = String(String(describing: error).prefix(300)) }
    sem.signal()
}
sem.wait(); emit()
