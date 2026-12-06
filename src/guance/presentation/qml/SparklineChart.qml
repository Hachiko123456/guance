import QtQuick
import QtQuick.Layouts

Item {
    id: chartRoot
    property var points: []
    implicitHeight: 112

    readonly property int pointCount: points ? points.length : 0
    readonly property int latestGrade: pointCount > 0 ? Number(points[pointCount - 1].cumulative_grade || 0) : 0

    Rectangle {
        anchors.fill: parent
        radius: Theme.radiusMd
        color: Theme.inset
        border.width: 1
        border.color: Theme.lineSubtle

        RowLayout {
            id: chartHeader
            visible: chartRoot.pointCount >= 2
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.topMargin: 7
            anchors.leftMargin: 10
            anchors.rightMargin: 10
            spacing: 6

            Text {
                text: "近 " + chartRoot.pointCount + " 局累计净级分"
                color: Theme.faint
                font.family: Theme.family
                font.pixelSize: 10
                Layout.fillWidth: true
            }

            Rectangle {
                implicitHeight: 18
                implicitWidth: latestGradeText.implicitWidth + 10
                radius: Theme.radiusPill
                color: chartRoot.latestGrade >= 0 ? Theme.accentSoft : Theme.dangerSoft
                Text {
                    id: latestGradeText
                    anchors.centerIn: parent
                    text: (chartRoot.latestGrade > 0 ? "+" : "") + chartRoot.latestGrade + " 级"
                    color: chartRoot.latestGrade >= 0 ? Theme.accent : Theme.danger
                    font.family: Theme.family
                    font.pixelSize: 10
                    font.bold: true
                }
            }
        }

        Canvas {
            id: canvas
            anchors.top: chartHeader.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            anchors.leftMargin: 8
            anchors.rightMargin: 8
            anchors.topMargin: 2
            anchors.bottomMargin: 8
            visible: chartRoot.pointCount >= 2

            onPaint: {
                var ctx = getContext("2d")
                ctx.clearRect(0, 0, width, height)
                var pts = chartRoot.points || []
                if (pts.length < 2 || width <= 8 || height <= 8)
                    return

                var minV = 0
                var maxV = 0
                for (var i = 0; i < pts.length; i++) {
                    var v = Number(pts[i].cumulative_grade || 0)
                    if (v < minV) minV = v
                    if (v > maxV) maxV = v
                }
                if (maxV === minV) {
                    maxV += 1
                    minV -= 1
                }
                var padX = 10
                var padY = 10
                var plotW = Math.max(1, width - padX * 2)
                var plotH = Math.max(1, height - padY * 2)
                function mapX(idx) {
                    return padX + (idx / (pts.length - 1)) * plotW
                }
                function mapY(val) {
                    return padY + (1.0 - (val - minV) / (maxV - minV)) * plotH
                }

                // Zero reference line
                var zeroY = mapY(0)
                ctx.save()
                ctx.strokeStyle = Theme.dark ? "rgba(144,164,180,0.28)" : "rgba(90,111,125,0.28)"
                ctx.lineWidth = 1
                ctx.setLineDash([4, 4])
                ctx.beginPath()
                ctx.moveTo(padX, zeroY)
                ctx.lineTo(width - padX, zeroY)
                ctx.stroke()
                ctx.restore()

                var positive = chartRoot.latestGrade >= 0
                var strokeCol = positive ? Theme.accent.toString() : Theme.danger.toString()

                // Soft gradient area to zero baseline
                ctx.save()
                ctx.beginPath()
                ctx.moveTo(mapX(0), zeroY)
                for (var a = 0; a < pts.length; a++) {
                    ctx.lineTo(mapX(a), mapY(Number(pts[a].cumulative_grade || 0)))
                }
                ctx.lineTo(mapX(pts.length - 1), zeroY)
                ctx.closePath()
                var grad = ctx.createLinearGradient(0, padY, 0, height - padY)
                if (positive) {
                    grad.addColorStop(0, Theme.dark ? "rgba(46,230,184,0.24)" : "rgba(10,132,112,0.20)")
                    grad.addColorStop(1, "rgba(46,230,184,0.01)")
                } else {
                    grad.addColorStop(0, Theme.dark ? "rgba(242,109,109,0.22)" : "rgba(201,66,59,0.18)")
                    grad.addColorStop(1, "rgba(242,109,109,0.01)")
                }
                ctx.fillStyle = grad
                ctx.fill()
                ctx.restore()

                // Main polyline
                ctx.save()
                ctx.strokeStyle = strokeCol
                ctx.lineWidth = 2.2
                ctx.lineJoin = "round"
                ctx.lineCap = "round"
                ctx.beginPath()
                for (var j = 0; j < pts.length; j++) {
                    var px = mapX(j)
                    var py = mapY(Number(pts[j].cumulative_grade || 0))
                    if (j === 0) ctx.moveTo(px, py)
                    else ctx.lineTo(px, py)
                }
                ctx.stroke()
                ctx.restore()

                // Point markers
                for (var k = 0; k < pts.length; k++) {
                    var mx = mapX(k)
                    var my = mapY(Number(pts[k].cumulative_grade || 0))
                    var isLast = k === pts.length - 1
                    ctx.beginPath()
                    ctx.arc(mx, my, isLast ? 4.2 : 2.6, 0, Math.PI * 2)
                    ctx.fillStyle = pts[k].won ? Theme.accent.toString() : Theme.danger.toString()
                    ctx.fill()
                    if (isLast) {
                        ctx.lineWidth = 1.5
                        ctx.strokeStyle = Theme.panel.toString()
                        ctx.stroke()
                    }
                }
            }
        }

        Connections {
            target: Theme
            function onDarkChanged() { canvas.requestPaint() }
        }
        onWidthChanged: canvas.requestPaint()
        onHeightChanged: canvas.requestPaint()

        Text {
            visible: chartRoot.pointCount < 2
            anchors.centerIn: parent
            text: chartRoot.pointCount === 1 ? "完成第 2 局后绘制净级分走势" : "暂无对局走势数据"
            color: Theme.faint
            font.family: Theme.family
            font.pixelSize: 12
        }
    }

    onPointsChanged: canvas.requestPaint()
}
