// H.264-only variant of arc_encode.swift for long synchronous comparisons.
import Foundation
import AVFoundation
import ImageIO
import CoreVideo
import CoreGraphics

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message+"\n").utf8))
    exit(1)
}
let args = CommandLine.arguments
guard args.count == 4,
      let fps = Int(args[3]), (1...120).contains(fps) else {
    fail("Usage: swift d1_mac/span_encode.swift PNG_DIRECTORY OUTPUT_PREFIX FPS")
}
let fm = FileManager.default
let directory = URL(fileURLWithPath: args[1], isDirectory: true)
let mp4 = URL(fileURLWithPath: args[2]+".mp4")
for dest in [mp4] {
    if fm.fileExists(atPath: dest.path) { fail("Refusing to overwrite \(dest.path)") }
    if !fm.fileExists(atPath: dest.deletingLastPathComponent().path) { fail("Missing output directory") }
}
func frameURL(_ i: Int) -> URL {
    directory.appendingPathComponent(String(format: "%04d.png",i))
}
let names = try fm.contentsOfDirectory(atPath: directory.path)
let count = names.filter { $0.hasSuffix(".png") && Int($0.dropLast(4)) != nil }.count
guard count > 0 else { fail("Missing 0000.png, 0001.png ...") }
for i in 0..<count { if !fm.fileExists(atPath:frameURL(i).path) { fail("Missing \(frameURL(i).path)") } }
func readFrame(_ i: Int) -> CGImage {
    let url = frameURL(i)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(src,0,nil) else {
        fail("Could not decode \(url.path)")
    }
    return image
}
let first = readFrame(0)
let w = (first.width + 1) / 2 * 2
let h = (first.height + 1) / 2 * 2
let writer = try AVAssetWriter(outputURL:mp4, fileType:.mp4)
writer.shouldOptimizeForNetworkUse = true
let compression: [String:Any] = [
    AVVideoAverageBitRateKey: min(w*h*fps/4, 90_000_000*8*fps/count),
    AVVideoMaxKeyFrameIntervalKey: fps * 2,
    AVVideoExpectedSourceFrameRateKey: fps,
    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    AVVideoAllowFrameReorderingKey: false
]
let settings: [String:Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey:w, AVVideoHeightKey:h, AVVideoCompressionPropertiesKey:compression
]
let input = AVAssetWriterInput(mediaType:.video,outputSettings:settings)
input.expectsMediaDataInRealTime = false
let bufferSettings: [String:Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String:w, kCVPixelBufferHeightKey as String:h,
    kCVPixelBufferCGImageCompatibilityKey as String:true,
    kCVPixelBufferCGBitmapContextCompatibilityKey as String:true
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput:input,sourcePixelBufferAttributes:bufferSettings)
guard writer.canAdd(input) else { fail("H264 input unavailable") }
writer.add(input)
func reportError(_ label:String) -> Never {
    fail(label + ": " + String(describing:writer.error as NSError?))
}
guard writer.startWriting() else { reportError("startWriting") }
writer.startSession(atSourceTime:.zero)
guard let pool = adaptor.pixelBufferPool else { reportError("pixelBufferPool") }
let cs = CGColorSpace(name: CGColorSpace.sRGB)!
let bits = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
func draw(_ image: CGImage, _ data: UnsafeMutableRawPointer?, _ width: Int, _ height: Int, _ stride: Int) -> CGContext {
    guard let ctx = CGContext(data:data,width:width,height:height,bitsPerComponent:8,bytesPerRow:stride,space:cs,bitmapInfo:bits) else { fail("Cannot allocate CGContext") }
    let bounds = CGRect(x:0,y:0,width:width,height:height)
    ctx.setFillColor(CGColor(gray:1,alpha:1))
    ctx.fill(bounds)
    ctx.interpolationQuality = .high
    ctx.draw(image,in:bounds)
    return ctx
}
func timestamp(_ n:Int) -> CMTime { CMTime(value:Int64(n),timescale:Int32(fps)) }
for i in 0..<count {
    autoreleasepool {
        let image = i == 0 ? first : readFrame(i)
        if image.width != first.width || image.height != first.height { fail("Frame \(i) dimensions differ") }
        let start = Date()
        while !input.isReadyForMoreMediaData {
            if writer.status != .writing || Date().timeIntervalSince(start) > 15 { reportError("Writer stalled at frame \(i)") }
            Thread.sleep(forTimeInterval:0.002)
        }
        var target: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil,pool,&target) == kCVReturnSuccess,
              let pixelBuffer = target else { fail("Cannot allocate CVPixelBuffer") }
        CVPixelBufferLockBaseAddress(pixelBuffer,[])
        _ = draw(image, CVPixelBufferGetBaseAddress(pixelBuffer),w,h,CVPixelBufferGetBytesPerRow(pixelBuffer))
        CVPixelBufferUnlockBaseAddress(pixelBuffer,[])
        guard adaptor.append(pixelBuffer,withPresentationTime:timestamp(i)) else { reportError("append \(i)") }
    }
}
writer.endSession(atSourceTime:timestamp(count))
input.markAsFinished()
let done = DispatchSemaphore(value:0)
writer.finishWriting { done.signal() }
guard done.wait(timeout:.now()+60) == .success, writer.status == .completed else { reportError("finishWriting") }
print("H264 MP4", w, h, fps, count)
