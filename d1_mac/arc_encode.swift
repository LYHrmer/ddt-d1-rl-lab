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
guard args.count >= 4 && args.count <= 6,
      let fps = Int(args[3]), (1...120).contains(fps) else {
    fail("Usage: encode PNG_DIRECTORY OUTPUT_PREFIX FPS [GIF_WIDTH=560] [GIF_FPS=10]\nOutput: OUTPUT_PREFIX.mp4 and OUTPUT_PREFIX.gif. Destination files must be new.")
}
let maxWidth = Int(args.count >= 5 ? args[4] : "560") ?? 0
let gifFPS = min(fps, Int(args.count >= 6 ? args[5] : "10") ?? 0)
guard maxWidth > 0, (1...33).contains(gifFPS) else { fail("Invalid GIF settings") }
let fm = FileManager.default
let directory = URL(fileURLWithPath: args[1], isDirectory: true)
let mp4 = URL(fileURLWithPath: args[2]+".mp4")
let gif = URL(fileURLWithPath: args[2]+".gif")
for dest in [mp4,gif] {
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
let gw = min(maxWidth,first.width)
let gh = max(1, Int((Double(gw*first.height) / Double(first.width)).rounded()))
let writer = try AVAssetWriter(outputURL:mp4, fileType:.mp4)
writer.shouldOptimizeForNetworkUse = true
let compression: [String:Any] = [
    AVVideoAverageBitRateKey: max(1_800_000, min(40_000_000, w*h*fps/4)),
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
let gifCount = max(1, Int((Double(count*gifFPS) / Double(fps)).rounded()))
guard let dst = CGImageDestinationCreateWithURL(gif as CFURL, "com.compuserve.gif" as CFString, gifCount, nil) else { fail("Cannot create GIF") }
CGImageDestinationSetProperties(dst, [kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFLoopCount:0]] as CFDictionary)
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
func centis(_ j:Int) -> Int { Int((Double(count*100*j)/Double(gifCount*fps)).rounded()) }
var j = 0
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
        if j < gifCount && i == (j*count + gifCount/2)/gifCount {
            let ctx = draw(image,nil,gw,gh,0)
            let delay = max(0.02, Double(centis(j+1)-centis(j))/100)
            let props = [kCGImagePropertyGIFDictionary:[kCGImagePropertyGIFDelayTime:delay, kCGImagePropertyGIFUnclampedDelayTime:delay]]
            CGImageDestinationAddImage(dst,ctx.makeImage()!,props as CFDictionary)
            j += 1
        }
    }
}
writer.endSession(atSourceTime:timestamp(count))
input.markAsFinished()
let done = DispatchSemaphore(value:0)
writer.finishWriting { done.signal() }
guard done.wait(timeout:.now()+60) == .success, writer.status == .completed else { reportError("finishWriting") }
guard j == gifCount,CGImageDestinationFinalize(dst) else { fail("GIF encoding failed") }
guard let decoded = CGImageSourceCreateWithURL(gif as CFURL,nil), CGImageSourceGetCount(decoded) == gifCount else { fail("GIF verification failed") }
print("\(count) frames, \(Double(count)/Double(fps))s. MP4 \(w)x\(h) @\(fps)fps. Looping GIF \(gw)x\(gh), \(gifCount) frames.")
